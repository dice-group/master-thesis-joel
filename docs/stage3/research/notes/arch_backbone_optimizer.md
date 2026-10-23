# Frontier LM Backbones and Optimizers (2025 to Oct 2026) for a Small (~1-3B active) Sparse Multilingual Model

Scope note: web research was capped at about 15 calls. Megatron support claims were checked directly against the local checkouts:
`external/Megatron-Bridge` @ f79fe71 (2026-07-12) and its `3rdparty/Megatron-LM` @ d0b3b77 (2026-06-04). Upstream main may have more. Claims marked **[unverified]** come only from secondary sources, or from the researcher's prior knowledge without a source fetched in this session.

## Q1: Hybrid linear attention (Qwen3-Next / Qwen3.5 / Qwen3.8-Flash-Next, Kimi Linear, MiniMax, Nemotron, Falcon-H1, Jamba, LongCat, DSA, gated attention)

### Takeaway
By Oct 2026 the Qwen line has settled on a 3:1 pattern of Gated DeltaNet and (gated or sparse) softmax attention, combined with ultra-sparse 512-expert MoE and MTP. The newest open release is **Qwen3.8-Flash-Next** (Aug 2026, 125B-A6B), which Qwen calls a "Qwen4 architecture preview". It adds Qwen Sparse Attention, a 51B n-gram embedding table and a 4-branch gated residual stream. Linear-attention hybrids are not uncontested: MiniMax dropped lightning attention for M2 after seeing multi-hop reasoning failures at scale. Kimi Linear claims the opposite at 48B-A3B.

### Cited Findings
**Qwen3.5 (Feb/Mar 2026)**
- Uses the same 3:1 Gated DeltaNet / gated full attention hybrid as Qwen3-Next. Flagship is 397B total / 17B active. Language coverage grew from 119 (Qwen3) to **201 languages**; the author warns that low-resource quality is not guaranteed. — [HF blog, mlabonne "Qwen3.5: Nobody Agrees on Attention Anymore"](https://huggingface.co/blog/mlabonne/qwen35)
- The small Qwen3.5 models (0.8B, 2B, 4B, 9B) are **dense** GDN hybrids. MoE variants are 35B-A3B, 122B-A10B and 397B-A17B. Small models were released under Apache-2.0 on 2 Mar 2026 with 262K native context. Secondary sources only. Exact layer counts are inconsistent between sources (e.g. 24 layers for 2B) **[unverified]**. — [Medium](https://medium.com/@meshuggah22/alibabas-qwen-3-5-small-models-perfect-for-on-device-ai-f804c6f2fd10), [Spheron](https://www.spheron.network/blog/deploy-qwen-3-5-gpu-cloud/), [insiderllm](https://insiderllm.com/guides/qwen-3-5-small-models-9b-beats-30b/)
- The same blog compares contemporaries: Kimi K2.5 uses MLA (1T total); GLM-5 uses MLA plus DeepSeek Sparse Attention; MiniMax M2.5 uses plain full attention (MHA) with 10B active. — [HF blog](https://huggingface.co/blog/mlabonne/qwen35)

**Qwen3.8-Flash-Next (Aug 2026): the "Qwen 3.8 flash next" the user mentioned**
- Model card spec:
  - 125B total / 6B active, plus a 51B n-gram embedding and a 4B MTP module (about 180B stored).
  - 48 layers, hidden size 2560. Layout is `12 x (3 x [Gated DeltaNet -> MoE] -> 1 x [Qwen Sparse Attention -> MoE])`.
  - GDN: 48 value heads, 16 QK heads, head dim 128.
  - QSA: 24 query heads, 2 KV heads, head dim 256, RoPE dim 64. Its MQA indexer has 4 query heads and 1 key head (dim 128). Budget is 512 blocks or 2048 tokens.
  - N-gram embedding: 20M bigram/trigram entries injected at layer 2.
  - Gated residual: 4 branches, bottleneck rank 320.
  - MoE: 512 experts, 10 routed + 1 shared, expert FFN dim 640.
  - 1 MTP layer trained multi-step. Vocab 248,320 (padded). Context 262K native, 1M with YaRN.
  - Source: [HF model card Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- Vendor benchmarks: SWE-bench Pro 62.5, **SWE-bench Multilingual 81.0** (vs Qwen3.7-Plus 75.8), GPQA-D 91.7, LiveCodeBench v6 91.9. Base model: MMLU-Pro 73.23, GSM8K 93.29. — [HF model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [IntuitionLabs](https://intuitionlabs.ai/articles/qwen3-8-flash-next-architecture-memory)
- Training details from a secondary summary of the tech report (arXiv 2608.30320), **[unverified]**:
  - Muon is used for 2-D linear weights. **AdamW is kept for the MoE router because Muon destabilized early router training.**
  - Training cost is said to be about 1/9 of Qwen3.7-Plus.
  - The model card lists no language count or token count.
  - Source: [IntuitionLabs](https://intuitionlabs.ai/articles/qwen3-8-flash-next-architecture-memory)
- Qwen3.7-Flash (Jul 2026) is API-only with an undisclosed architecture. Qwen3.8-Flash is the production API version. — [OrcaRouter](https://www.orcarouter.ai/blog/qwen-3-8-flash-vs-qwen-3-7-flash), [Qwen on X](https://x.com/Alibaba_Qwen/status/2092591393424515114)

**Qwen3-Next (Sep 2025)**
- 80B-A3B; 3:1 GDN : gated attention; 512 experts (10 routed + 1 shared); MTP. The vendor claimed it beats Qwen3-32B at less than 10% of the training cost and gives more than 10x throughput beyond 32K context **[unverified this session; Qwen blog not fetched]**. The expert layout is corroborated by the Qwen3.8 card, which says its MoE "matches Qwen3-Next-80B-A3B". — [IntuitionLabs](https://intuitionlabs.ai/articles/qwen3-8-flash-next-architecture-memory)

**Gated attention (Qwen; NeurIPS 2025 best paper)**
- Compared 30 gating variants on 15B MoE and 1.7B dense models trained on 3.5T tokens. The winner is a head-specific sigmoid gate on the SDPA output. It gives consistent quality gains and better stability, tolerates larger learning rates, and removes attention sinks and massive activations. It also improves long-context extrapolation. It is used in Qwen3-Next. — [arXiv 2505.06708 / NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html), [HF papers](https://huggingface.co/papers/2505.06708)

**Kimi Linear (Oct 2025)**
- 48B-A3B. KDA (Kimi Delta Attention, a refinement of GDN with finer-grained gating) is interleaved with MLA at about 3:1. Context is 1M; MIT license. Against a full-MLA baseline on the same recipe it claims:
  - up to 6x faster TPOT at 1M context
  - 75% less KV cache
  - RULER@128k 84.3 vs 81.3
  - MMLU-Pro 51.0 vs 47.2, GPQA-D 62.1 vs 57.1
  - These numbers come via secondary reposts and are vendor claims. — [DevelopersDigest](https://www.developersdigest.tech/blog/kimi-linear-attention-architecture-hn-analysis), [OrcaRouter](https://www.orcarouter.ai/blog/kimi-linear-adoption-what-we-know), [Medium](https://medium.com/@cenghanbayram35/kimi-linear-a-revolutionary-attention-mechanism-for-ai-models-03f4de12047c)

**MiniMax-M1 to M2: reversal to full attention**
- MiniMax says efficient attention has "not yet definitively beaten full attention in a real-world, industrial-grade system". Their reasons:
  - Hybrids looked fine on public benchmarks but failed on **multi-hop reasoning at scale**, which they caught only with internal proxy metrics.
  - Linear and sparse attention have immature kernel and inference infrastructure.
  - These variants are fragile when the state is stored in low precision.
  - Source: [MiniMax blog](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model), [HF mirror](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model), [LMSYS](https://www.lmsys.org/blog/2025-11-04-miminmax-m2)
- A Chinese-language report says GDN and Mamba2 variants were also tested and fell behind as context grew **[secondary]**. — [woshipm](https://www.woshipm.com/ai/6288079.html)

**Nemotron 3 Nano (Dec 2025)**
- Hybrid Mamba-2 + GQA with granular MoE: 6 of 128 experts active, 31.6B total / 3.2B active (3.6B including embeddings), 1M context.
- Claims up to 3.3x throughput vs GPT-OSS-20B and Qwen3-30B-A3B.
- LatentMoE is listed for Super/Ultra on NVIDIA's family page. Whether Nano uses it is disputed between sources.
- Source: [Nano tech report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf), [Nemotron 3 paper arXiv 2512.20856](https://arxiv.org/html/2512.20856v1), [family page](https://research.nvidia.com/labs/nemotron/Nemotron-3)
- Local Bridge recipe confirms the layer pattern: `hybrid_layer_pattern="MEMEM*EMEMEM*...EMEMEMEME"` (M = Mamba2, E = MoE, * = attention, so very few attention layers). — local `src/megatron/bridge/recipes/nemotronh/nemotron_3_nano.py:43`

**LongCat-Flash (Meituan, Sep 2025)**
- 560B MoE with **zero-computation (identity) experts**. Activated parameters vary per token from 18.6B to 31.3B (about 27B average). Load is balanced with a PID-controlled expert bias. ScMoE (shortcut-connected MoE) widens the window for compute/communication overlap.
- Trained on more than 20T tokens in 30 days; inference above 100 tok/s.
- Source: [arXiv 2509.01322](https://arxiv.org/pdf/2509.01322)

**DeepSeek-V3.2 DSA**
- A lightning indexer selects the top-k tokens (about 2048) per query on top of MLA. It is now reused by GLM-5. — [HF blog](https://huggingface.co/blog/mlabonne/qwen35). The DSA mechanism details are from prior knowledge **[unverified this session]**.

**Falcon-H1, Jamba**
- Not re-researched this session. From prior knowledge **[unverified]**: Falcon-H1 runs attention and Mamba-2 heads *in parallel* within each layer and spans 0.5B to 34B; Falcon-H1 tech report arXiv 2507.22448. Jamba / Jamba-1.5 interleaves Mamba and attention at 1:7 with MoE.

### Inferences
- For a 1-3B-active model trained at short context (2-8K), most of the efficiency win of linear attention (KV cache, long-context decoding) does not show up during pretraining. What matters is quality per FLOP. Gated attention is a nearly free, well-evidenced gain and should be the default.
- GDN hybrids are worth a controlled ablation. Grounds for trying them:
  - Qwen ships them down to 0.8B dense.
  - Megatron-Core supports them natively.
- Grounds for caution:
  - MiniMax's multi-hop failure warning.
  - Our multilingual evals would need retrieval and multi-hop probes, not only perplexity.
- Long context matters most if the study uses **byte-level or weak-tokenizer** inputs for low-resource scripts. With 3-4x longer sequences, a 3:1 GDN hybrid (or Mamba2 hybrid) becomes much more attractive.
- Qwen3.8 novelties (QSA, n-gram embedding, gated residual) are attractive for multilingual work. N-gram embeddings especially may help morphologically rich languages and poorly tokenized scripts. However, they are not in Megatron and have little published evidence yet.

### Gaps
- I did not fetch the Qwen3.8-Flash-Next tech report (arXiv 2608.30320). Still unconfirmed:
  - QSA indexer design
  - n-gram table hashing
  - the Muon/AdamW router split
  - token count
  - language count
- I did not fetch the Kimi Linear paper itself (arXiv 2510.26692), so the numbers above are secondary.
- No primary small-scale (≤3B active) head-to-head of GDN hybrids vs full attention on *multilingual* data was found.

## Q2: MoE refinements (fine-grained/ultra-sparse, shared experts, aux-loss-free, null experts, upcycling, MoD, MoR, looped)

### Takeaway
The strongest quantitative guidance is Ling's efficiency-leverage law: the MoE gain depends mainly on the **activation ratio** and the compute budget, and granularity has an optimum. The frontier now sits at about 2-4% activation: 10/512 experts in Qwen, 8/256 plus a shared expert in Ling. Zero-compute experts (LongCat) and looped/recursive depth (Ouro, MoR) are newer, less proven levers.

### Cited Findings
- Ling (Ant) fit over 300 models up to 28B. Efficiency leverage follows power laws in activation ratio and compute; granularity has a non-linear optimum. Ling-mini-beta (0.85B active, 1T tokens) matched a 6.1B dense model at more than 7x less compute. Ling 2.0 uses 256 routed experts, 8 active, 1 shared (3.5% activation), with more than 7x predicted leverage. — [arXiv 2507.17702](https://arxiv.org/html/2507.17702v2), [arXiv 2510.22115](https://arxiv.org/pdf/2510.22115)
- Qwen3-Next and Qwen3.8-Flash-Next use 512 experts with 10 routed + 1 shared and a very small expert FFN (640 in Qwen3.8). — [HF card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- Nemotron 3 Nano activates 6/128 experts; Super/Ultra add LatentMoE (experts work in a down-projected latent dimension). — [Nemotron 3 paper](https://arxiv.org/html/2512.20856v1), [family page](https://research.nvidia.com/labs/nemotron/Nemotron-3)
- Zero-computation experts plus PID bias balancing give adaptive per-token compute. — [LongCat-Flash](https://arxiv.org/pdf/2509.01322)
- **Ouro (looped LM)**:
  - 1.4B and 2.6B LoopLMs trained on 7.7T tokens match 4B and 8B transformers. Ouro-2.6B scores MMLU-Pro 55.73 vs Qwen3-8B 53.72 (secondary).
  - Knowledge capacity stays at about 2 bits/parameter, so the gain is in "knowledge manipulation", not storage.
  - The best results come near the trained maximum of 4 recurrence steps.
  - Source: [arXiv 2510.25741](https://arxiv.org/html/2510.25741v2)
- **Mixture-of-Recursions** (NeurIPS 2025): shared recursive layer stack with token-level routers that decide recursion depth. Attention is computed only over tokens still active at each depth. — [arXiv 2507.10524](https://arxiv.org/abs/2507.10524)
- Aux-loss-free balancing (DeepSeek-V3 expert bias) is the standard default. It is exposed in Megatron-Core as `moe_router_enable_expert_bias`, alongside `seq_aux_loss` and `global_aux_loss` balancing types. Shared experts are exposed as `moe_shared_expert_intermediate_size` and `moe_shared_expert_gate`; latent MoE as `moe_latent_size`. — local `megatron/core/transformer/transformer_config.py` (lines ~632-845)

### Inferences
- For a 1-3B-active model, a Ling-style configuration is the best-evidenced choice: about 3-4% activation, about 64-256 fine-grained experts, 1 shared expert, aux-loss-free bias. Pushing to 512 experts at small hidden size (2048) increases all-to-all overhead and makes experts very thin, so validate granularity against the Ling optimum.
- Massive multilinguality is a plausible case for expert specialization, since more total parameters help store more language knowledge. Ouro's 2 bits/param finding suggests the opposite for looping: it does **not** add knowledge capacity. Looping is therefore a poor fit when the bottleneck is coverage of 500 languages, and is better suited to reasoning.
- Zero-compute experts and MoD/MoR are not in Megatron-Core (no `zero_expert` or identity-expert path found locally). Adding them would be custom work.

### Gaps
- No MoE upcycling or Mixture-of-Depths results for 2025-2026 were fetched.
- No MoR benchmark numbers were retrieved.
- No multilingual-specific expert-granularity study was found.

## Q3: MLA vs GQA at small scale; MTP at small scale

### Takeaway
Evidence for MLA over GQA at ≤3B active is thin. MLA's main win is KV-cache size at inference, and hybrids reduce KV pressure anyway. MTP is cheap to enable in Megatron (`mtp_num_layers`), but its quality benefit at small scale is historically weak.

### Cited Findings
- Kimi Linear pairs KDA with MLA; Qwen3.8's QSA uses GQA-like 24Q/2KV; Nemotron 3 Nano uses GQA. Frontier small-active models are therefore split between the two. — [HF card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [Nemotron 3 Nano report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf)
- The Qwen3-Next Bridge recipe sets `mtp_num_layers = 1` and `mtp_loss_scaling_factor = 0.1`. Megatron supports MTP layers inside hybrid patterns (MTP depth inferred from `hybrid_layer_pattern`). — local `src/megatron/bridge/recipes/qwen/qwen3_next.py:62-63`, `3rdparty/Megatron-LM/megatron/training/arguments.py:767-864`
- Prior knowledge, **[unverified this session]**: Gloeckle et al. 2024 (arXiv 2404.19737) found multi-token prediction *hurts* small models and helps only from about 3B+ dense parameters. DeepSeek-V3 reported benchmark gains from 1-depth MTP at large scale.

### Inferences
- Default to GQA plus an output gate at small scale. Treat MLA as optional (`mla_provider.py` exists in Bridge).
- Keep MTP at depth 1 with a small loss weight as an ablation. It also gives a speculative-decoding head.

### Gaps
- No 2025-2026 controlled MLA-vs-GQA ablation at ≤3B active was found within this session's budget.

## Q4: Optimizers (Muon / MuonClip, SOAP, Dion), MoE and small-scale validity, Megatron availability

### Takeaway
Muon is mainstream (Moonlight, Kimi K2, reportedly Qwen3.8) and **is supported in this repo's Megatron-Core and Bridge**. Available variants: TP-aware Muon, distributed Muon, AdaMuon/NorMuon, plus SOAP and Lion via `emerging_optimizers`; QK-clip is supported too. Tuned-baseline studies suggest the gain over AdamW shrinks toward about 1.1x near 1B. Routers may need AdamW.

### Cited Findings
- **Moonlight / "Muon is Scalable"**: reports about 2x compute efficiency over AdamW for compute-optimal training. Moonlight is a 3B/16B MoE trained on 5.7T tokens and beats an AdamW control (Moonlight-A). — [arXiv 2502.16982](https://arxiv.org/abs/2502.16982)
- A tuned-baseline study (Wen et al. 2025, via a secondary blog) reports Muon speedups of 1.3-1.4x at ≤520M parameters and about 1.1x at 1.2B, projected to vanish at 7B+. **[unverified]** — [Vizuara blog](https://vizuaraai.github.io/vizuara-ai-daily/muon-optimizer/)
- MONA (2026), a Nesterov-accelerated Muon, beats Muon on validation loss at 1B and 6B MoE scales. At 68B-A3B, AdamW remains competitive on some code benchmarks. — [arXiv 2605.26842](https://arxiv.org/pdf/2605.26842)
- Hyperparameter transfer for large MoE (2026). — [arXiv 2608.20061](https://arxiv.org/pdf/2608.20061)
- A Portuguese LLM effort (Tucano 2) piloted AdamW vs AdamW+Muon at about 25B tokens before adopting Muon. This is relevant precedent for a non-English language model. — [arXiv 2603.03543](https://arxiv.org/pdf/2603.03543)
- Qwen3.8-Flash-Next reportedly uses Muon for 2-D weights and AdamW for the router because of early router instability **[unverified, secondary]**. — [IntuitionLabs](https://intuitionlabs.ai/articles/qwen3-8-flash-next-architecture-memory)
- **Local Megatron support**:
  - `megatron/core/optimizer/muon.py`, `emerging_optimizers.py` (registers `muon` = `TensorParallelMuon` and `adaptive_muon` = AdaMuon/NorMuon; auto-registers SOAP, Lion, etc. from the external `emerging_optimizers` package), `layer_wise_optimizer.py`, `qk_clip.py`.
  - TransformerConfig `qk_clip`, `qk_clip_alpha=0.5`, `qk_clip_threshold=100` (MuonClip-style).
  - Bridge `training/optim.py` routes any optimizer named `*muon*` or `*soap*` to `get_megatron_muon_optimizer`. `recipes/utils/optimizer_utils.py::distributed_muon_with_cosine_annealing` uses `optimizer="dist_muon"` (momentum 0.95, Nesterov, spectral scale, 5 Newton-Schulz steps, `muon_tp_mode="blockwise"`, scalar params on Adam or Lion).
  - `recipes/kimi/kimi_k2.py` defaults to `optimizer_type="muon"`. The Moonlight-16B recipe uses precision-aware **Adam**, not Muon.
- No Dion implementation was found in local Megatron-Core (`grep dion` returned nothing). SOAP is available only through the optional `emerging_optimizers` dependency.

### Inferences
- At 1-3B active, Muon is worth one controlled A/B against tuned AdamW. Expect about 1.1-1.4x token efficiency, not 2x. If router instability appears, keep the router on AdamW; this would need a param-group override, which `emerging_optimizers.py` supports through `ParamKey` overrides.
- Muon's TP blockwise mode and distributed variant are needed for multi-GPU runs. Check that the cluster env has the `emerging_optimizers` package installed.

### Gaps
- The primary Wen et al. tuned-baseline paper was not fetched.
- No Muon-vs-AdamW evidence on *multilingual* or low-resource-language balance was found.
- No 2025-2026 SOAP or Dion LLM pretraining numbers were fetched.

## Q5: What Megatron Bridge / Megatron-Core actually supports (local checkout)

### Takeaway
Everything in the Qwen3-Next / Nemotron-H / DSA / MiniMax-M2 / Kimi-K2 families has Megatron code paths. **Kimi Linear KDA, Qwen3.8 QSA/n-gram/gated-residual, zero-compute experts, MoD/MoR and looping do not.**

### Cited Findings (all local paths under `external/Megatron-Bridge/`)
- **Gated DeltaNet**: `3rdparty/Megatron-LM/megatron/core/ssm/gated_delta_net.py`. Kernels come from FLA (`fla.ops.gated_delta_rule.chunk_gated_delta_rule`, `fla.modules.convolution.causal_conv1d`), with a torch fallback; the install requirement is `pip install flash-linear-attention`. Enabled through TransformerConfig `experimental_attention_variant='gated_delta_net'` plus `linear_attention_freq`.
- **DSA**: `experimental_attention_variant='dsa'`, implemented in `megatron/core/transformer/experimental_attention_variant/dsa.py`. Bridge model `models/glm_moe_dsa/glm5_bridge.py`.
- **Gated attention**: TransformerConfig `attention_output_gate`.
- **Mamba2 hybrids**: `megatron/core/ssm/mamba_*`, `megatron/core/models/hybrid/*`. Bridge `models/mamba`, `models/nemotronh`. Recipes `recipes/nemotronh/{nemotronh,nemotron_nano_v2,nemotron_3_nano,nemotron_3_super}.py`.
- **Qwen3-Next**: `models/qwen/qwen3_next_bridge.py` and `recipes/qwen/qwen3_next.py`. Only 80B-A3B pretrain/SFT/PEFT configs exist; there is no small-scale recipe.
- **Qwen3.5**: `models/qwen_vl/qwen35_vl_bridge.py` and `qwen35_vl_provider.py` (dense 27B and MoE 397B variants per docs). There is no Qwen3.5 recipe module. — [NVIDIA docs](https://docs.nvidia.com/nemo/megatron-bridge/0.4.0/apidocs/bridge/bridge.models.qwen_vl.qwen35_vl_bridge.html)
- **No Qwen3.8 bridge** was found locally or in docs search.
- **Other bridges**:
  - `models/minimax_m2`
  - `models/kimi/kimi_bridge.py` (K2; recipe `recipes/kimi/kimi_k2.py` with Muon)
  - `recipes/moonlight/moonlight_16b.py`
  - `mla_provider.py`
  - `models/deepseek`
  - `models/olmoe`
  - `models/bailing` (Ling)
- **MoE flags**: `moe_router_enable_expert_bias`, `moe_shared_expert_*`, `moe_latent_size`, `moe_router_dtype`, MTP `mtp_num_layers`.
- **Not found**: KDA/Kimi Linear, zero/identity experts, MoD/MoR, looped depth.

### Inferences
- The cheapest path to a frontier-style small sparse model is a custom Bridge provider built from `GPTModelProvider` / Qwen3-Next provider fields. It would combine:
  - GDN 3:1 (`linear_attention_freq=4`), `attention_output_gate=True`
  - fine-grained MoE with a shared expert, `moe_router_enable_expert_bias`
  - `mtp_num_layers=1`
  - `dist_muon` with optional `qk_clip`
  - The same stack also gives a clean full-attention control by switching GDN off.
- A Nemotron-H-style Mamba2 hybrid is the second fully supported comparison arm.

### Gaps
- Upstream Megatron-LM/Bridge main after Jun/Jul 2026 was not checked. Newer support (e.g. KDA, Qwen3.8) may exist upstream.

## Q6: What is likely to matter for multilingual

### Takeaway
Direct multilingual ablation evidence for these architectures is scarce. The best signals are indirect: vocabulary size, language coverage, and total-parameter capacity via sparsity. Long context matters mainly with byte-level or poorly tokenized scripts.

### Cited Findings
- Qwen3.5 expanded to 201 languages on the hybrid GDN backbone; low-resource quality is not guaranteed. — [HF blog](https://huggingface.co/blog/mlabonne/qwen35)
- Qwen3.8-Flash-Next uses a 248K vocabulary and a 51B n-gram embedding table, and reports SWE-bench Multilingual 81.0. No language count is given. — [HF card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- Looped LMs do not add knowledge capacity (about 2 bits/param). — [Ouro](https://arxiv.org/html/2510.25741v2)
- MiniMax reports that hybrid weaknesses appear on multi-hop/retrieval tasks that public benchmarks miss. — [MiniMax](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model)

### Inferences
- **Total parameters (sparsity) is the most multilingual-relevant lever.** Fine-grained MoE at low activation ratio adds storage for many languages at fixed FLOPs, consistent with Ling's EL law.
- Depth vs width: looping and recursion trade capacity for compute, so they are a poor fit for 500-language coverage.
- Large vocabularies (about 250K) and n-gram embeddings shift capacity into lookup tables that cost almost no FLOPs, a plausible multilingual win. This is untested in Megatron.
- With byte-level or character-heavy tokenization, sequences grow 3-4x. That favors GDN or Mamba2 hybrids during pretraining, both for speed and for state that stays constant as sequences grow.
- Evaluation should include long-context retrieval and multi-hop probes per language family to catch the MiniMax-type failure mode.

### Gaps
- No published controlled study of hybrid linear attention vs full attention, or Muon vs AdamW, on massively multilingual (200+ language) pretraining was found.
