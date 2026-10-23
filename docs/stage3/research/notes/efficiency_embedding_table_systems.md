# Efficient Systems for Training LMs with Huge Hashed N-gram / Memory Tables (Megatron-Core blueprint, Oct 2026)

Scope: Engram-style hashed n-gram memory (1-20B params) added to a small MoE, trained with Megatron-Core on 4-8 H100-80GB (4 GPUs/node, large host RAM). Local Megatron checkout inspected: `external/Megatron-Bridge/3rdparty/Megatron-LM` at commit `d0b3b77549` (2026-06-04). Labels: **[paper]** = stated in the primary source, **[code]** = read in source code, **[inference]** = my derivation/arithmetic, **[unverified]** = from memory or a secondary source and not confirmed in this session.

## Q1. How Engram and LongCat-Flash-Lite implement and train the tables

### Takeaway
Engram does the hashing on the host in the reference code. It shards the tables row-wise across GPUs in training, using an All-to-All to fetch rows forward and to send gradients back, and trains them with plain Adam at 5x the base LR and zero weight decay. The backbone uses Muon. The often-quoted "<3% overhead with a 100B table offloaded" is an **inference** number, not a training number. LongCat-Flash-Lite (31.4B of 68.5B params in n-gram embeddings) gives the architecture rules but publishes no optimizer, sharding or throughput details for training. Over-Encoding has the only measured **training** overhead for row-sharded huge embeddings: -4.6% to -8.3% throughput.

### Cited Findings
**Engram (arXiv 2601.07372, deepseek-ai/Engram)**
- Architecture: suffix 2- and 3-grams (max n = 3; adding 4-grams was slightly worse at a fixed 1.6B budget), K = 8 hash heads per n-gram order, and one prime-sized table per (order, head). A lightweight multiplicative-XOR hash is used. Retrieved vectors from all orders and heads are concatenated into the memory vector. — [Engram paper](https://arxiv.org/html/2601.07372)
- Appendix Table 5: Engram-27B uses Engram vocab size 2,262,400. Engram-40B uses 7,239,680. Both use d_mem = 1280, 8 heads, layers [2, 15], n-grams [2, 3], combined with mHC, tokenizer compression, conv zero-init, **LR multiplier x5, weight decay 0.0, embedding optimizer Adam**. Backbone: Muon, base LR 4e-4, step decay, WD 0.1, batch 1280 x seq 4096, 50k steps (262B tokens). — [Engram paper](https://arxiv.org/html/2601.07372)
- Parameter counts: Engram-27B has 26.7B total, of which 5.7B is Engram, with routed experts cut from 72 to 55. Engram-40B has 39.5B total with 18.5B Engram. All models activate 3.8B params. — [Engram paper](https://arxiv.org/html/2601.07372)
- Gating: the hidden state is the query and the memory is key/value. Query and key are RMSNorm'ed, then a scaled dot product goes through a sigmoid. With mHC (M = 4 branches), W_V is shared and W_K is per branch, all fused into one FP8 dense matmul. A depthwise causal Conv1D follows (kernel 4, dilation = max n-gram order, SiLU, residual, zero-init so the module starts as identity). — [Engram paper](https://arxiv.org/html/2601.07372)
- Placement: layer 2 is the best single layer. The 3B-MoE / 1.6B-memory ablation used layers 2 and 6 (val loss 1.768 vs 1.808 baseline). — [Engram paper](https://arxiv.org/html/2601.07372)
- Tokenizer compression: NFKC plus lowercasing canonicalises token IDs and cuts the effective 128k vocab by 23%. — [Engram paper](https://arxiv.org/html/2601.07372)
- **Training system:** tables are sharded across GPUs. All-to-All gathers the active rows in forward and dispatches gradients in backward. **Inference:** tables are offloaded to host DRAM and prefetched asynchronously over PCIe, overlapped with the earlier blocks. Deterministic addressing means the indices are known as soon as the tokens are known. A multi-level HBM/DRAM/NVMe cache that exploits Zipfian access is *proposed, not evaluated*. — [Engram paper](https://arxiv.org/html/2601.07372)
- Offload overhead (inference, H800, 512 sequences of length 100-1024, 100B-param Engram in host memory): 4B dense goes from 9,031.62 to 8,858.28 tok/s (about 1.9%), and 8B dense from 6,315.52 to 6,140.02 tok/s (about 2.8%). — [Engram paper](https://arxiv.org/html/2601.07372)
- Scaling: the sweep goes from 2.58e5 to 1.0e7 memory slots (up to about 13B added params) on a 3B-MoE (0.56B active, 100B tokens). The loss curve over the MoE/Engram split is U-shaped, with the optimum at about 75-80% MoE / 20-25% Engram. — [Engram paper](https://arxiv.org/html/2601.07372)
- Reference code (`engram_demo_v1.py`):
  - Hashing runs on the **CPU in NumPy** and is moved over with `torch.from_numpy`. There are per-layer odd multipliers (`r*2+1`, seed `seed + 10007*layer_id`) and per-n `mix = XOR(mix, tokens[k]*multipliers[k])`. Every head of an order shares `mix` and differs only in its prime modulus (`head_hash = mix % prime`). The primes come from a custom `find_next_prime` (sympy `isprime`) and are kept unique across the model.
  - All heads live in **one `nn.Embedding`** with an `offsets` buffer. Defaults: `engram_vocab_size=[129280*5]*2`, `n_embed_per_ngram=512`, `n_head_per_ngram=8` (64 dims per head), `layer_ids=[1,15]`, `kernel_size=4`, `pad_id=2`. The gate applies a signed sqrt before the sigmoid.
  - Attention, MoE and mHC are mocked. The code notes that production use needs optimized kernels and distributed training. — [engram_demo_v1.py](https://raw.githubusercontent.com/deepseek-ai/Engram/main/engram_demo_v1.py), [repo](https://github.com/deepseek-ai/Engram)
- Follow-up "Memory Grafting" (arXiv 2605.20948) fills memory values offline with frozen hidden states of a pretrained model on frequent n-grams. It uses exact longest-suffix-match lookup with a hashed Engram fallback. At 2.8B scale the average benchmark score is 53.86, against 51.95 for MoE and 52.43 for vanilla Engram (abstract only; systems details not read). — [Memory Grafting](https://arxiv.org/abs/2605.20948)

**LongCat-Flash-Lite (arXiv 2601.21204)**
- 68.5B total params, of which 31.4B (46%) are n-gram embeddings. Activated params are 2.9-4.5B (zero-experts). The MoE layer has 256 FFN experts and 128 zero-experts, top-12. Pretraining is 11T tokens at 8k, then 1.5T tokens mid-training at 128k. — [LongCat-Flash-Lite](https://arxiv.org/html/2601.21204)
- Formulation: the base token embedding (V0 = 128k) is added to N-gram lookups, scaled by 1/((N-1)K+1). Each order n has K sub-tables of width D/((N-1)K), each with its own projection W_{n,k}, so the total param count does not depend on N and K. It is applied at the **input embedding** (the per-layer variants PLE/PLNE were not used at scale). — [LongCat-Flash-Lite](https://arxiv.org/html/2601.21204)
- Hash: polynomial rolling hash `(sum_j t_{i-j} * V0^j) mod V_n`. Collisions spike when V_n is near an integer multiple of V0, so table sizes should stay well away from multiples of V0. — [LongCat-Flash-Lite](https://arxiv.org/html/2601.21204)
- Ablations: N in 3-5 is near-optimal. N = 2, K = 1 is clearly worse, and N >= 3, K >= 2 is robust. "Embedding amplification" (sqrt(D) scale or LayerNorm on the embedding output) cuts loss by about 0.02. — [LongCat-Flash-Lite](https://arxiv.org/html/2601.21204)
- When it helps: only past the expert-count sweet spot. The crossover against more experts is at a total/active ratio slightly above 20, with NE at about 50% of params, and the rule is to spend no more than 50% on NE. Wider models benefit more (at 1.3B active it still wins at ratio 50; at 280M it loses beyond 30). Gains shrink beyond about 20 layers. — [LongCat-Flash-Lite](https://arxiv.org/html/2601.21204)
- Inference: an "N-gram Cache" with custom CUDA kernels keeps n-gram IDs on device. The speculative-decoding draft uses a plain embedding. **No optimizer, LR, WD, sharding or quantified overhead numbers for the tables are published.** — [LongCat-Flash-Lite](https://arxiv.org/html/2601.21204)

**Over-Encoding / Over-Tokenized Transformer (arXiv 2501.16975)**: the most useful *training-systems* datapoint
- n = 3 with m = 12.8M rows per n-gram table (OE-12.8M). Hash: `sum z_i * V^(i-1) mod m`. Multiple embedders use moduli m + 2*index. m must be coprime with V, since gains dropped when m was a multiple of V. Each table is split into k slices, each with its own projection, chosen so that d_model/(n*k) is about 256. — [Over-Encoding](https://arxiv.org/html/2501.16975)
- Embedding params: 13.1B (OLMoE-1.3B + OE-12.8M) and 26.3B (OLMoE-7B). — [Over-Encoding](https://arxiv.org/html/2501.16975)
- **Systems:** the table is **row-sharded across all DP ranks** with a TP-style lookup: 2 all-to-alls in forward and 1 in backward. Without this, FSDP was 25% slower and ran out of memory above m = 5e6. With it, m = 1e7 lost under 5% throughput. Measured on 32 A100 for OLMoE-1.3B: 1.211 to 1.155 M tok/s (-4.63%). On 64 A100 for OLMoE-7B: 0.494 to 0.453 M tok/s (-8.3%). The theoretical FLOP overhead is only +0.35-0.38%, so the overhead is all-to-all communication and grows with DP size. — [Over-Encoding](https://arxiv.org/html/2501.16975)
- Scaling: L = 2.6754 - 0.0256*log10(m); every 4x increase in m lowers loss by about 0.015. No table optimizer or LR is given. — [Over-Encoding](https://arxiv.org/html/2501.16975)

**SCONE (arXiv 2502.01637)**: a different design, using frequency-selected "f-grams" (up to 1B, n <= 5) whose embeddings come from a jointly trained f-gram *transformer*. The embeddings are precomputed and offloaded only at inference.
- Storage at d = 2048, 16-bit: 10M f-grams take 41.4 GB of RAM or 77.3 GB of SSD. 100M take 413.6 GB of RAM. 1B take 7.67 TB of SSD. — [SCONE](https://arxiv.org/html/2502.01637)
- Training FLOPs per sequence (x1e13): 2.73 for the baseline, 4.94 with 10M f-grams, 5.57 with 1B. Experiments ran on 4 nodes x 8 H100. — [SCONE](https://arxiv.org/html/2502.01637)
- Because training runs a contextual model rather than a table lookup, it does not need sparse-table systems. It is less relevant to an Engram-style Megatron implementation. — [SCONE](https://arxiv.org/html/2502.01637)

### Inferences
- **[inference] Engram table geometry.** 2 layers x 2 orders x 8 heads x 2,262,400 rows x 80 dims = 5.79B, close to the stated 5.7B. The same formula with 7,239,680 rows gives 18.5B, matching Engram-40B exactly. So "Engram vocab size" is the row count **per (layer, order, head) table** (about 2.26M rows), and each head row is **80 dims** (1280/16 in BF16 = 160 B per row). 2,262,400 = 129,280 x 17.5 and 7,239,680 = 129,280 x 56 are the starting points before rounding to primes. The ~16 KB-per-token figure follows: 2 layers x 1280 x 2 B = 5 KB of embeddings fetched per token, per layer pair.
- **[inference] The "<3%" figure should not be quoted as a training overhead.** For training, the closest measured analogue is Over-Encoding's 4.6-8.3% on A100 with FSDP and all-to-all. On a single 4-8 GPU NVLink/NVSwitch domain the all-to-all is intra-node, so the overhead should be at the low end. This is unverified until measured.
- **[inference]** For a 1-20B memory on a small MoE, the sizing heuristics from both papers fit together. Engram puts about 20-25% of sparse params in memory, LongCat caps it at 50% and needs a total/active ratio above about 20, and wide-and-shallow models benefit most. With a small MoE (for example 0.5-1B active), a 1-5B table is near Engram's optimum. 20B is only justified if the MoE itself is about 60B+ total.

### Gaps
- Engram does not publish a training-throughput overhead, whether its Adam is dense or lazy/sparse, the table init std, its GPU hash kernel, or its sharding code. The repo is a data-flow demo only.
- LongCat-Flash-Lite publishes no N, K, D or V_n for the production model, no table optimizer, and no training-systems numbers. Its Fig. 8b throughput values are only in the plot.
- No Megatron-based Engram implementation was found, official or community (search: "Engram Megatron implementation"). The community fork [8b-is/Engram](https://github.com/8b-is/Engram) adds a Rust and Python engine, not Megatron.

## Q2. Meta Memory Layers at Scale, UltraMem/UltraMemV2, and PEER systems details

### Takeaway
Meta's memory layers needed a custom EmbeddingBag kernel: about 3 TB/s forward versus under 400 GB/s for PyTorch, and about 6x end to end. They shard values **column-wise (along the embedding dim)** on a dedicated process group. UltraMem shards row-wise or column-wise over DP x TP subgroups inside Megatron 3D parallelism, uses a fused lookup-reduce kernel and overlaps it with dense compute, and trains values at **10x LR decaying linearly to 1x**.

### Cited Findings
- **Memory Layers at Scale (arXiv 2412.09764):**
  - Product-key memory with sqrt(N) half-keys. The vanilla layer has 2^10 half-keys, giving about 1M values. Memory+ goes to 4M/16M/64M values, and 64M is listed as 128B memory params. The 8B-scale model uses 4096^2 (about 16M) values, "64B memory parameters". Value dim equals the model dim and key dim is half of it.
  - One value pool is shared across 3 memory layers (stride 4 or 8). Memory+ adds a SiLU gate, out = (y * silu(x^T W1))^T W2, and uses qk-norm for stability. — [Memory Layers at Scale](https://arxiv.org/html/2412.09764)
- **Kernels:** a custom CUDA EmbeddingBag forward reaches about 3 TB/s on H100 (3.35 TB/s peak) versus under 400 GB/s in PyTorch. Three backward variants were built: atomics (up to about 5x over PyTorch), row-level locks, and atomic-free "reverse_indices". The latter two win when dim > 128 and load is balanced. End to end the op is about 6x faster than PyTorch. — [Memory Layers at Scale](https://arxiv.org/html/2412.09764)
- **Sharding:** values are sharded **along the embedding dim**. Indices are all-gathered across the memory process group, and each worker does lookup and pooling for its own column slice, so the full output is never materialised on one rank. The process group is independent of TP, CP and PP. No optimizer, LR, throughput or MFU numbers are given in the paper text. — [Memory Layers at Scale](https://arxiv.org/html/2412.09764)
- **Code:** [facebookresearch/memory](https://github.com/facebookresearch/memory) is built on Meta Lingua. `lingua/product_key/xformer_embeddingbag.py` holds the fast embedding-bag kernel and `lingua/product_key/colwise_embeddingbag.py` the column-wise memory parallelism. It uses one process per GPU via torchrun or SLURM. No optimizer details appear in the README. — [repo](https://github.com/facebookresearch/memory)
- **UltraMem (arXiv 2411.12364):**
  - The value table is sharded over DP x TP (sub)groups. **Number-wise (row) partitioning** does an all-to-all of indices, a lookup, and a return for weighted-sum pooling. **Dimension-wise** does an all-gather of indices and an all-to-all of the pooled embeddings. Indices are int and embeddings BF16. A halved v_dim reduces both, and a larger top-m increases both.
  - Built on Megatron 3D parallelism. The paper notes that PP cannot hold a single layer larger than one device and TP is limited to small groups. It adds a **fused lookup-reduce op** and **asynchronous overlap of the memory layer with dense compute**. — [UltraMem](https://arxiv.org/html/2411.12364v1)
- **UltraMem optimization:**
  - β = (0.9, 0.95) and WD 0.1 globally. **Value LR starts at 10x the base LR and decays linearly to 1x** by the end of training (the original PKM used a constant 1e-3).
  - Values are initialised from N(0, E/(2*k*H*L)) to target an output of N(0, 1/(2L)). Tucker rank r = 2 with an auxiliary loss (α = 0.001, τ = 0.15).
  - Implicit Value Expansion E = 4 costs +6.6% FLOPs. Inference is up to about 6x faster than MoE at batch 64 on A100. The largest model has 20M slots. — [UltraMem](https://arxiv.org/html/2411.12364v1)
- **UltraMemV2:** scales to 120B total / 2.5B active, putting a memory layer in every block and simplifying value expansion to single linear projections. It reports parity with 8-expert MoE at equal compute and params, with much lower memory access. No systems details were found in the summaries checked. — [UltraMemV2 ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10009579)
- **PEER (arXiv 2407.04153):** 1024^2 = 1,048,576 single-neuron experts. Up- and down-projections are stored as two embedding tables (`w_down_embed`, `w_up_embed`) and fetched by product-key top-k, with h = 8 heads, k = 16 (128 active neurons/token) and query BatchNorm. The authors say efficiency needs a fused lookup-plus-einsum kernel. No wall-clock numbers are reported. — [PEER](https://arxiv.org/html/2407.04153)

### Inferences
- **[inference]** Engram's lookup is **unpooled** (the per-head rows are concatenated, not summed), and each row is narrow (64-80 dims, 128-160 B). It is a gather/scatter-add, not a top-k bag. Meta's kernel lesson still applies: PyTorch's default embedding forward and especially backward are far from HBM bandwidth, and the dense `embedding_dense_backward` would materialise a full-table gradient.
- **[inference]** Column (dim) sharding suits the 1-3 memory layers with wide values in Meta's design. For Engram's narrow 80-dim heads it gives poor per-rank granularity (10-20 dims per rank). **Row sharding with all-to-all (as in Engram and Over-Encoding) is the better fit**, and the per-rank shards can simply be whole (order, head) tables or contiguous row ranges of the concatenated table.

### Gaps
- Meta Memory Layers' value optimizer and LR are not in the paper text read here. **[unverified]** The original PKM (Lample et al., 2019) used sparse updates with a higher LR (constant 1e-3, which UltraMem also cites) for the values.
- UltraMemV2 sharding and kernel details and any UltraMem training-throughput numbers were not found.

## Q3. Recommender-system practice (TorchRec, FBGEMM TBE, HugeCTR): what transfers

### Takeaway
FBGEMM's TBE (`SplitTableBatchedEmbeddingBagsCodegen`) is the most reusable piece. It batches many tables into one kernel, **fuses the backward pass with the optimizer update** (so no full-table gradient is ever formed), supports Adam, partial-row-wise Adam and exact row-wise Adagrad, and can place tables in HBM, UVM, UVM with an HBM cache (LRU/LFU), or host. TorchRec adds a planner and row-, column- and table-wise sharding with all-to-all. That is exactly the Engram training pattern.

### Cited Findings
- TBE training op: "The backward operator is fused with optimizer. Thus, the embedding tables are updated during backward." — [FBGEMM TBE training docs](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/tbe_ops_training.html)
- Optimizers (`EmbOptimType`): ADAM, EXACT_ADAGRAD, **EXACT_ROWWISE_ADAGRAD**, EXACT_SGD (default), LAMB, LARS_SGD, **PARTIAL_ROWWISE_ADAM**, PARTIAL_ROWWISE_LAMB, ENSEMBLE_ROWWISE_ADAGRAD, EMAINPLACE_ROWWISE_ADAGRAD. **NONE** skips the update and returns a sparse weight gradient, which allows an external optimizer. — [FBGEMM TBE training docs](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/tbe_ops_training.html)
- Placement (`EmbeddingLocation`): DEVICE (HBM), MANAGED (UVM), **MANAGED_CACHING** (UVM with an HBM cache), and HOST. The cache uses LRU (default) or LFU, with `cache_load_factor` defaulting to 0.2 of total rows. `stochastic_rounding=True` is the default for non-FP32 weights. `optimizer_state_dtypes` maps state names (`momentum1`, `momentum2`, ...) to dtypes. The docs page lists only FP32/FP16 for `weights_precision`. — [FBGEMM TBE training docs](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/tbe_ops_training.html)
- TBE GPU training originally supported only FP32 optimizer states. Multi-dtype states were added later. — [FBGEMM PR #2524](https://github.com/pytorch/FBGEMM/pull/2524)
- TorchRec sharding types: data-parallel, table-wise, row-wise, table-wise-row-wise, column-wise, and table-wise-column-wise. — [TorchRec concepts](https://docs.pytorch.org/torchrec/_sources/concepts.rst.txt)
- Sharded embeddings use one all-to-all for lookups in forward and one for gradients in backward. The slowest shard bounds the step, which motivates load-balanced sharding planners (AutoShard, NeuroShard). — [AutoShard](https://ar5iv.arxiv.org/html/2208.06399), [NeuroShard](https://github.com/daochenzha/neuroshard/blob/main/README.md)

### Inferences
- **[inference] What transfers directly:**
  1. **Fused backward and optimizer.** This removes the dense table gradient, the largest memory hazard.
  2. **Row-wise Adagrad.** It needs one FP32 scalar per row instead of 2 x dim FP32 values for Adam, a 160x reduction at dim 80. It is the default for recommendation embeddings at extreme scale.
  3. **Row-wise sharding with all-to-all.**
  4. **The UVM and HBM cache** for tables larger than HBM, which suits Zipfian n-gram access.
  5. **Stochastic rounding** for FP16/BF16 tables without FP32 master weights.
- **[inference] What does not transfer cleanly:**
  1. Rec models are trained with very high embedding LRs and Adagrad-style optimizers. There is no published LM evidence that row-wise Adagrad matches Adam for Engram tables, since Engram used Adam. Treat it as an ablation.
  2. TBE pooling assumes bags. An Engram lookup is one index per (token, table), which needs a sequence/unpooled mode. **[unverified]** TorchRec's `EmbeddingCollection` uses TBE in an unpooled mode (`PoolingMode.NONE`), which should cover this.
  3. TorchRec's `DistributedModelParallel` and planner assume TorchRec owns the model wrapper, which conflicts with Megatron DDP. It is better to use the FBGEMM TBE op directly inside a Megatron module and write the all-to-all yourself.
- **[unverified]** HugeCTR/SOK (NVIDIA Merlin) offers similar GPU embedding caches and sharding, but its TF/HugeCTR-centric API makes it a poor fit for Megatron. It was not investigated further.

### Gaps
- The exact BF16 `weights_precision` and FP8 support status in current FBGEMM (the docs page shows FP32/FP16 only), and current release-level support for `optimizer_state_dtypes` BF16 moments, were not confirmed.

## Q4. Optimizer-state memory and how to keep tables from dominating HBM

### Takeaway
Under Megatron's default mixed-precision distributed optimizer, a parameter costs about 16-18 B, and the BF16 weight plus the grad buffer is replicated on every DP rank. A 10B table would therefore need 40-60 GB per GPU before any optimizer sharding, which is infeasible. The tables must be row-sharded and kept out of the dense DDP grad buffer, with a sparse or fused optimizer and compact states.

### Cited Findings
- Megatron OptimizerConfig: `use_precision_aware_optimizer` allows `main_params_dtype`, `exp_avg_dtype` and `exp_avg_sq_dtype` other than FP32 (FP32 is asserted otherwise). It also has `optimizer_cpu_offload`, `optimizer_offload_fraction` and `overlap_cpu_optimizer_d2h_h2d` (the HybridDeviceOptimizer in `optimizer/cpu_offloading/`). — [code] `megatron/core/optimizer/optimizer_config.py` lines ~187-206 and 344-475, and `optimizer/cpu_offloading/README.md` in the local checkout
- Megatron DDP registers **every** `requires_grad` parameter into contiguous param/grad buffers, grouped by (param dtype, grad dtype, is_expert_parallel), and registers grad-accumulation hooks for all of them. `is_expert_parallel = not getattr(param, 'allreduce', True)`. — [code] `megatron/core/distributed/distributed_data_parallel.py` ~L110-125 and ~L345-355, `param_and_grad_buffer.py` ~L833-860
- PyTorch's EmbeddingBag is under 400 GB/s versus 3 TB/s for a custom kernel. — [Memory Layers at Scale](https://arxiv.org/html/2412.09764)
- Over-Encoding hit OOM above m = 5e6 under plain FSDP, before it adopted row sharding. — [Over-Encoding](https://arxiv.org/html/2501.16975)

### Inferences (bytes per table parameter; P = table params, W = number of GPUs holding shards)
| Scheme | Bytes/param | 5B table | 20B table |
|---|---|---|---|
| Megatron default (BF16 param + FP32 grad + FP32 master + FP32 m,v), dense, replicated across DP (dist-opt only shards the 12 B of optimizer state) | 2+4 replicated, plus 12/W | 30 GB + 60/W GB per GPU | 120 GB + 240/W GB (impossible) |
| Row-sharded, FP32 master + FP32 Adam, BF16 working copy, sparse/fused (no grad buffer) | 14-16 per shard | 70-80 GB total, 9-10 GB/GPU on 8 GPUs | 280-320 GB total, 35-40 GB/GPU on 8 GPUs, or host |
| Row-sharded, BF16 weights + BF16 m,v + stochastic rounding (no master) | 6 | 30 GB total, 3.75 GB/GPU on 8 GPUs | 120 GB total, 15 GB/GPU on 8, 30 GB/GPU on 4 |
| Row-sharded, FP32 weights + row-wise Adagrad (1 FP32 per row; dim 80, so +0.05 B/param) | ~4.05 | ~20 GB total | ~81 GB total |
| Row-sharded, BF16/FP16 weights + row-wise Adagrad + SR | ~2.05 | ~10 GB total | ~41 GB total, 5 GB/GPU on 8 |
| FP8 table storage (inference only, or with SR) | ~1 + state | — | — |

- **[inference]** On 4-8 H100s (320-640 GB HBM in total), a **5B Engram table fits in HBM with full FP32 Adam** when row-sharded (about 10-20 GB/GPU). A **20B table fits in HBM only with BF16 Adam states** (15-30 GB/GPU) or with row-wise Adagrad. Otherwise, place it in host DRAM with FP32 Adam states (about 300 GB/node) via TBE MANAGED_CACHING or a custom CPU-side sparse Adam.
- **[inference] Activations are small.** Per micro-batch of 16k tokens, the gathered embeddings are 16k x 1280 x 2 B = 42 MB per Engram layer. The table-gradient traffic is the same size per layer, versus 2-20 GB/step for a dense gradient reduction of the table.
- **[inference] Weight decay and Adam semantics.** Engram uses WD 0 on tables, which avoids the problem of decoupled WD shrinking untouched rows on every step. With dense Adam, untouched rows still move because of momentum. With lazy/sparse Adam (torch `SparseAdam`, TBE ADAM) they do not. Engram does not specify which it used, so this difference is a real ablation axis and the choice should be recorded.
- **[inference] Init.** Engram zero-inits only the conv, so the gate output starts small. UltraMem's scaled-normal init (variance E/(2kHL)) and LongCat's "standard init plus embedding amplification" are the documented alternatives.

### Gaps
- Bytes per row of FBGEMM's internal state for PARTIAL_ROWWISE_ADAM (believed to be a full-dim m and a per-row v) were not confirmed from source.
- There are no published comparisons of row-wise Adagrad versus Adam versus lazy Adam for LM n-gram tables.

## Q5. Parallelism: sharding vs replication, EP/distributed-optimizer interaction, checkpointing

### Takeaway
Shard tables row-wise across the (data-parallel x expert-parallel) ranks of the node and use an all-to-all for indices and embeddings in forward and for gradients in backward. This is the method Engram, Over-Encoding and UltraMem converged on. Do not replicate the tables: replication duplicates memory and turns sparse updates into a dense all-reduce. Keep the table parameters outside Megatron's dense DDP buffers (or mark them so they are not reduced), and checkpoint them as row-offset ShardedTensors.

### Cited Findings
- Engram: shard across GPUs with All-to-All forward (rows) and backward (gradients). — [Engram paper](https://arxiv.org/html/2601.07372)
- Over-Encoding: row-shard across **all DP ranks**, 2 all-to-alls forward and 1 backward, under 5% throughput loss at m = 1e7, with overhead growing with DP size. — [Over-Encoding](https://arxiv.org/html/2501.16975)
- UltraMem: shard over DP x TP subgroups (row or dim), with per-method communication formulas. — [UltraMem](https://arxiv.org/html/2411.12364v1)
- Megatron optimizer param grouping is keyed by (merged overrides, is_expert_parallel). Param groups are all-gathered across ranks because "Distributed checkpoint requires all ranks to have the same param groups". Expert-parallel groups get their own optimizer instance (`filter_fn=lambda g: g['is_expert_parallel']`), reduced over the expert-data-parallel group. — [code] `megatron/core/optimizer/__init__.py` `_get_param_groups` ~L299-412 and ~L1110-1147
- Megatron dist-checkpointing strategies available include `fully_parallel.py`, `filesystem_async.py`, `torch.py` and `checkpointable.py`. — [code] `megatron/core/dist_checkpointing/strategies/`

### Inferences
- **[inference] Recommended topology for 4-8 H100.** Use one memory process group equal to all ranks of the job (W = 4 or 8), which is intra-node on 4 GPUs. Row-shard the concatenated table (for example by `global_row % W`, or a contiguous block per rank after hashing). Forward per Engram layer:
  1. Compute hash indices on the GPU.
  2. Bucket the indices by owner and all-to-all the counts and indices.
  3. Do a local gather.
  4. All-to-all the rows back and unpermute.

  Backward runs the reverse all-to-all of row-gradients, then a local dedup/segment-sum and a fused sparse optimizer update. The volume is about 2 x tokens x d_mem x 2 B per layer, tiny relative to MoE token dispatch.

  The all-to-all can reuse Megatron's MoE token-dispatcher style (`all_to_all` in `tensor_parallel/mappings`). **[unverified]** That helper exists with suitable split-size arguments and was not inspected in this session.
- **[inference] Overlap.** Indices depend only on input token IDs, so the whole lookup for layers 2 and ~L/2 can be issued at the start of forward on a side CUDA stream. This is Engram's inference prefetch idea applied to training and hides the communication behind layers 0-1.
- **[inference] Interaction with expert parallelism.**
  - *Option A, cleanest:* the table is not an `nn.Parameter` seen by Megatron DDP. A buffer-owned table with a custom `autograd.Function` and a fused optimizer (FBGEMM TBE, or a Triton/torch sparse Adam) updates during backward or after `optimizer.step()`. It is then invisible to the DDP grad buffer, grad clipping, and the distributed optimizer. You must still include its grad norm in global clipping, or skip clipping for it. Engram does not say whether the tables were clipped.
  - *Option B, quick prototype:* keep a row-sharded `nn.Parameter`, mark it `allreduce=False` so Megatron treats it as expert-parallel, and choose EP so the expert-DP group has size 1 (for example EP = W). Megatron then never reduces its gradient, which is correct because the backward all-to-all already routed every gradient to its owner. The cost is a **dense local grad buffer plus dense Adam over the shard**, about 16-18 B/param per shard: 5B / 8 GPUs comes to about 11 GB, workable, and 20B / 8 GPUs to about 45 GB, not workable. This relies on the expert-param code path and is untested.
  - Either way, set `param.is_embedding_or_output_parameter = True` or add a ParamKey override. See Q6.
- **[inference] PP/CP/sequence packing.**
  - With PP, the table shards for layer l belong to its stage. Sharding across all ranks then means cross-stage all-to-alls, so prefer one memory group per PP stage, or avoid PP entirely at this scale, since a small MoE on 4-8 GPUs rarely needs it.
  - With CP, the suffix n-gram at a chunk boundary needs the previous n-1 tokens from the previous chunk. Compute the hashes on the full sequence before the CP split (in the dataloader or on rank 0 of the CP group).
  - With packed documents, decide whether n-grams cross EOD boundaries. Resetting is more principled; the Engram demo only left-pads with `pad_id`.
- **[inference] Checkpointing.**
  - Emit `ShardedTensor.from_rank_offsets(key, local_rows, (0, rank, W))` for the table and for each optimizer state, so the checkpoint can be resharded to a different W.
  - Size: 20B params x (2 B BF16 + 8 B FP32 m,v + 4 B master) = about 280 GB per checkpoint, so use the async filesystem strategy and keep fewer checkpoints. Row-wise Adagrad brings it to about 41-81 GB.
  - Optionally checkpoint tables less often than the backbone. Inconsistent resume semantics would need care.
- **[inference] Multilingual corpus note.** For 200-500+ languages, the n-gram space and the collision pressure grow. Choose primes coprime with V (and far from multiples of V; LongCat and Over-Encoding both saw degradation there). Be cautious with Engram's lowercasing and NFKC compression for scripts where case or diacritics carry meaning. Log per-language table hit and collision statistics for auditability.

### Gaps
- No public Engram or Over-Encoding code for the training all-to-all was found, and there are no measured all-to-all overheads on H100 NVSwitch at 4-8 GPUs.
- Whether Megatron's `allreduce=False` path tolerates a non-expert module (Option B) without assertion failures in the optimizer or checkpointing has not been tested.

## Q6. Does Muon apply to embedding tables? Reusable open implementations

### Takeaway
No. Engram trains the backbone with Muon and the tables with Adam. Megatron's built-in Muon routes params to Adam only if they are non-2D or flagged `is_embedding_or_output_parameter`, so a new 2D n-gram table **would be silently orthogonalised by Muon unless flagged**. Reusable pieces include FBGEMM TBE/TorchRec, Meta's xformers embedding-bag kernel, torch `SparseAdam`, and the Engram demo hashing code. There is no ready-made Megatron Engram.

### Cited Findings
- Engram: backbone Muon, tables Adam (x5 LR, WD 0). — [Engram paper](https://arxiv.org/html/2601.07372)
- Megatron emerging optimizers: "Default param overrides: route non-linear/embedding params to Adam" via `_is_nonlinear_or_embedding(param) = getattr(param, 'is_embedding_or_output_parameter', False) or len(param.shape) != 2`. `LanguageModule` sets this flag only on `embedding.word_embeddings.weight` and `output_layer.weight`. Groups can override `optimizer` per ParamKey (`OptimizerConfig.optimizer`: "Can be overridden per-parameter group via config_overrides"). — [code] `megatron/core/optimizer/emerging_optimizers.py` ~L82-130, `models/common/language_module/language_module.py` L211-217, `optimizer_config.py` L208-211
- Megatron `ParamKey(name=glob, attr=..., predicate=ParamPredicate(...))` with `ParamGroupOverride` (for example `max_lr`, `min_lr`, `wd_mult`, `optimizer`). Overrides from all matching keys are merged. `decoupled_lr` already applies a separate LR to params flagged `is_embedding_or_output_parameter`. — [code] `optimizer_config.py` L13-110, `optimizer/__init__.py` L120-125 and L223-230
- Reusable code:
  - [FBGEMM TBE](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/tbe_ops_training.html): fused sparse optimizers and UVM caching.
  - [TorchRec](https://docs.pytorch.org/torchrec/_sources/concepts.rst.txt): sharding planner and all-to-all.
  - [facebookresearch/memory](https://github.com/facebookresearch/memory): `xformer_embeddingbag.py` and `colwise_embeddingbag.py`.
  - [deepseek-ai/Engram demo](https://raw.githubusercontent.com/deepseek-ai/Engram/main/engram_demo_v1.py): hashing, prime selection, gate and conv.

### Inferences
- **[inference] Why not Muon.** Muon's Newton-Schulz orthogonalises the whole 2D update matrix. Table rows are independent, sparsely activated memories, so coupling them through a 2.26M x 80 orthogonalisation is meaningless and expensive. It would also force a dense gradient. Use Adam (Engram), or test row-wise Adagrad. For the Megatron override, set `is_embedding_or_output_parameter = True` on the table, or better, add a ParamKey for `*engram*.table*` with `{'optimizer': 'adam', 'max_lr': 5*lr, 'min_lr': 5*min_lr, 'wd_mult': 0.0}`. Note that the flag also pulls the table into `decoupled_lr` if that is enabled. If the table is outside Megatron's optimizer (Option A in Q5), none of this applies, but the dense parts of the Engram module (W_K, W_V, conv, norms) should stay with the backbone optimizer: Muon for 2D projections, Adam for norms and conv.
- **[inference] Implementation blueprint (Megatron-Core, orchestration-side where possible).**
  1. **`EngramConfig`** fields: layers (for example [1, L/2]), orders (2, 3), heads per order (8), rows per table (prime, coprime with V and unique), head dim (64-80), tokenizer-compression map, LR multiplier (5), WD (0), optimizer (adam | rowwise_adagrad), placement (hbm | managed_caching | host).
  2. **GPU hashing:** an int64 elementwise `mix ^= shift(tokens, k) * mult[k]`, then `% prime` per head, plus the per-table offsets. Do it in the data pipeline (it is free and handles CP and packing) or as a torch/Triton op at the start of forward. Hashing cost is negligible.
  3. **`ShardedHashedEmbedding` `autograd.Function`:**
     - Forward: dedup indices (`torch.unique` with inverse), bucket by owner, all-to-all, local gather (a TBE unpooled forward or a Triton gather), all-to-all back, then index by inverse.
     - Backward: segment-sum the grads per unique row (avoid atomics on hot rows, since Zipfian 2-grams are hot), reverse all-to-all, owner-side fused Adam or row-wise Adagrad.
     - Launch on a side stream at the start of forward for every Engram layer.
  4. **Engram module inside the `TransformerLayer` spec** (custom `ModuleSpec` submodule before attention, or a residual branch): RMSNorm'ed key/query sigmoid gate, value projection, and zero-initialised causal depthwise conv (kernel 4, dilation 3).
  5. **Optimizer wiring:** either a custom optimizer stepped alongside the Megatron `ChainedOptimizer`, or the ParamKey override (Option B). Include the table grad norm in clipping or skip clipping for it, and record the choice.
  6. **Checkpoint:** `sharded_state_dict()` returning row-offset ShardedTensors for the weights and optimizer states, saved with async save.
  7. **Benchmarks to run:**
     - Step time with and without Engram at 1B, 5B and 20B.
     - All-to-all time per layer.
     - Lookup kernel bandwidth (target above 1.5-2 TB/s effective, versus under 0.4 for naive PyTorch per Meta).
     - Table HBM usage.
     - Hit and collision rates per language.

  Expected overhead is a few percent (measured anchors: Over-Encoding -4.6 to -8.3% training on A100; Engram -1.9 to -2.8% inference with host offload). **[inference, unverified]**
- **[inference]** Where code should live per this repo's AGENTS.md: the Engram module and table op could live in an orchestration-side package that plugs into Bridge via ModuleSpec and optimizer `config_overrides`, avoiding edits to `3rdparty/Megatron-LM`. Only a generic sparse-embedding/optimizer hook would merit a Bridge patch.

### Gaps
- No published LM study evaluates Muon (or Muon variants) on n-gram or memory tables. The "no Muon for embeddings" recommendation rests on Engram's choice, Megatron's defaults, and the reasoning above.
- No open, Megatron-compatible, end-to-end Engram/Over-Encoding training implementation was found as of 2026-10-23. Community efforts beyond the 8b-is fork were not located.
