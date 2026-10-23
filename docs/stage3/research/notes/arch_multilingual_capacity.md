# Architectural Methods to Mitigate the Curse of Multilinguality and Allocate Capacity Across 500+ Languages in Small LMs (as of Oct 2026)

Sourcing note: items marked **[verified this session]** were checked against an arXiv abstract page, a search snippet quoting the abstract, or the local TeX source in `external/research/master_thesis/.reference-paper-sources/`. Items marked **[prior knowledge, not re-fetched]** come from well-known papers. The URL is the canonical arXiv link, but I did not re-read the numbers in this session, so the report writer should treat them as lower confidence. Stage 1 context: 32-expert Top-1 MoE cut the 12->200-language penalty by 83% vs dense, and more language coverage favors more experts.

## Q1. Language-, script- and family-aware MoE routing in pretraining

### Takeaway
Routing analyses from 2025-2026 agree on a "U-shape". Routing is language-specific in early and late layers and language-agnostic (shared) in middle layers, and languages in the same family route similarly. The useful interventions are light: steering the router at inference, family-grouped experts, and language-prior routing during continual pretraining. All of them were shown in post-hoc, continual-pretraining (CPT) or upcycling settings. I found no paper that trains a 200-500+-language MoE from scratch with explicit language, script or family routing and compares it against a learned-router MoE at matched compute. That is the clearest novelty niche.

### Cited Findings
- **Bandarkar et al., "Multilingual Routing in Mixture-of-Experts" (UCLA/Fudan, arXiv 2510.04694, ICLR 2026)** [verified this session]
  - Finding: MoE LLMs route language-specifically in early and late decoder layers but show strong cross-lingual routing alignment in middle layers. A language's performance correlates strongly with how similar its middle-layer routing is to English.
  - Intervention: an inference-time steering method promotes the middle-layer experts that English uses most. It gives consistent +1-2% gains across 2 tasks, 3 models and 15+ languages (e.g., MGSM-Bengali 0.776 -> 0.824).
  - Negative result: steering outside the middle layers, or toward multilingual-specialized experts, degrades performance.
  - Links: [arXiv](https://arxiv.org/html/2510.04694v1), [ICLR](https://iclr.cc/virtual/2026/poster/10008774)
- **arXiv 2601.14050 (Jan 2026), "Understanding Multilingualism in MoE LLMs: Routing Mechanism, Expert Specialization, and Layerwise Steering"** [verified this session, abstract level]
  - Same-family languages share routing distributions, and distant languages use more distinct expert subsets.
  - Middle layers act as "language-agnostic capacity hubs". The paper proposes routing-guided steering toward shared experts tied to dominant languages.
  - Link: [arXiv](https://www.arxiv.org/abs/2601.14050)
- **"Leveraging Routing Dynamics in MoE Models for Efficient Language Adaptation" (arXiv 2605.29714, May 2026)** [verified this session, snippet]
  - Setup: continual multilingual pretraining of English-centric OLMoE.
  - Finding: CPT produces diffuse, language-agnostic routing in early and middle layers, and language specialization emerges mainly in the final layers. Vocabulary overlap strongly shapes routing.
  - Method: updating language-specific and shared experts in the final MoE layers only, touching less than 2% of parameters.
  - Link: [arXiv](https://arxiv.org/html/2605.29714v1)
- **RISE (arXiv 2604.03592, 2026)** [verified this session, snippet]: selects language-specific experts (shallow and deep layers) plus shared experts (middle layers) per layer, then trains only that subnetwork. Link: [arXiv](https://arxiv.org/html/2604.03592v1)
- **Other 2026 routing papers** [titles only]: "Mixture of Experts for Low-Resource LLMs" (arXiv 2605.17598) analyses how routing behaves for under-exposed languages. "Routing-Aligned Fine-Tuning for Multilingual Downstream Tasks in MoE" is arXiv 2605.28306. Links: [2605.17598](https://arxiv.org/pdf/2605.17598), [2605.28306](https://arxiv.org/pdf/2605.28306)
- **DMoE, "Group then Scale: Dynamic MoE Multilingual LM" (ACL 2025, arXiv 2506.12388)** [verified this session]
  - Method: measures per-layer parameter deviation after monolingual tuning to estimate language similarity. The layers with the largest deviation become MoE layers, where "one expert module serves one group of similar languages".
  - Scale: 18 to 128 languages.
  - Reported gain: in the 128-language extension it beats Branch-Train-MiX by 1.1 PPL on average, with the largest gains on unseen and low-resource languages.
  - Model size is not given on the abstract page.
  - Links: [arXiv](https://arxiv.org/pdf/2506.12388), [code](https://github.com/znlp/DMoE)
- **LOLA (arXiv 2409.11272)** [verified this session, snippet]
  - Open, massively multilingual sparse-MoE decoder (160+ languages per the paper; that count was not re-fetched).
  - The authors report that learned routing exploits implicit phylogenetic patterns and may alleviate the curse of multilinguality.
  - Link: [arXiv](https://arxiv.org/pdf/2409.11272)
- **Counterpoint, "Mixture of Languages" (HAL preprint)** [verified this session, snippet]: for multilingual **encoder** pretraining, the authors conclude that MoEs are unsuitable at large scale. The benefit may therefore depend on architecture or objective. Link: [HAL](https://hal.sorbonne-universite.fr/hal-05375709v1/document)
- **MoE-LPR (AAAI 2025, arXiv 2408.11396)** [verified this session]
  - Stage 1: upcycles a dense LLM to MoE, freezes the original parameters and trains the new experts on expansion-language data only.
  - Stage 2: language-prior routing with less than 1% replay data protects the original languages.
  - Inference cost is unchanged while total parameters grow.
  - This is a CPT/extension method, not pretraining.
  - Link: [arXiv](https://arxiv.org/pdf/2408.11396)
- **Lory (Zhong et al., Princeton/Meta, arXiv 2405.03133)** [verified this session]
  - Method: fully differentiable MoE via parameter-space expert merging (SMEAR-style), with causal segment-level routing and similarity-based data batching to encourage expert specialization.
  - Scale: 150B tokens from scratch, up to 32 experts, 30B total / 1.5B active parameters.
  - Reported gains: +13.9% perplexity and +1.5-11.1% downstream vs parameter-matched dense. It is competitive with token-level MoE.
  - The sign convention of the "+13.9% perplexity" figure is ambiguous in the abstract.
  - Link: [arXiv](https://arxiv.org/pdf/2405.03133)
  - Relevance: similarity batching is a natural hook for language- or family-grouped batches.
- **NLLB-200 / NLLB-MoE (Meta, arXiv 2207.04672)** [prior knowledge, not re-fetched]
  - Scale: 54.5B-parameter sparsely gated MoE translation model over 200 languages.
  - Low-resource directions overfit under MoE. Mitigations were Expert Output Masking (EOM) and higher dropout.
  - Routing analyses found language-specific experts in the decoder, with experts in some layers clustering by language family.
  - Link: [arXiv](https://arxiv.org/abs/2207.04672)
- **Older MT evidence (arXiv 2212.07571)** [verified this session, snippet]: "low-resource directions globally suffer more from random routing". This argues for structured, language-aware routing for the long tail. Link: [arXiv](https://arxiv.org/pdf/2212.07571)
- **Search negative** [verified this session]: an extended search for from-scratch MoE pretraining with a language-ID, script or family router returned only CPT, upcycling and post-hoc expert-selection work.

### Inferences
- The U-shape evidence suggests a concrete from-scratch design for Megatron:
  - early and late layers get language-, script- or family-conditioned routing (hard prior or biased logits), or extra fine-grained experts;
  - middle layers get shared or learned routing, possibly with a DeepSeekMoE-style shared expert.
  - In Megatron-Core MoE this needs only a per-layer router variant that adds a learned or fixed bias indexed by a language/family ID carried in the batch. It does not need new parallelism.
- Stage 1 found that more languages favor more experts. This fits the "distinct expert subsets for distant languages" finding: expert count acts as per-family capacity. A natural follow-up is to test whether family-aware routing reaches the 32-expert gain with fewer experts, or extends it at 500+ languages.
- Risks:
  - hard language routing breaks code-switching and token-level mixing;
  - it needs reliable document-level LID, which the corpus already uses for sampling;
  - it can starve low-resource-family experts, as in the NLLB overfitting;
  - it interacts with load-balancing losses.
  - Soft biasing, or capacity-weighted family grouping (DMoE-style), is safer than strict language experts.

### Gaps
- I found no from-scratch, compute-matched comparison of learned-router vs language-, script- or family-routed MoE at 200-1000 languages.
- I did not verify DeepSeek's or Qwen's own reports on language specialization of experts in their MoE technical reports. They were not reached within the search budget.
- I did not retrieve hierarchical (family -> language) router papers at pretraining scale.
- I did not fetch DMoE's base model size or full numbers.

## Q2. Modular approaches and curse-of-multilinguality scaling laws

### Takeaway
Scaling-law evidence (ATLAS, Chang et al., He et al.) shows that the curse is real but mild per language. ATLAS fits a capacity exponent phi=0.11 and a data-transfer exponent psi=-0.04. Model size N mitigates the curse more than data D, and growing coverage by r needs about r^0.97 more compute. Modular methods (X-MOD, BTM/BTX, X-ELM, DMoE) beat dense joint training at matched compute, but have mostly been tested at 16-128 languages. Goldfish shows that tiny monolingual models beat large multilingual ones on perplexity for many of 350 languages, a strong reminder of how big per-language capacity contention is.

### Cited Findings
- **ATLAS (Google, arXiv 2510.22037)** [verified this session from local TeX]
  - Scale: 774 training runs, 10M-8B parameters, 400+ training languages, 48 evaluation languages.
  - Transfer matrix: 38x38 = 1444 language pairs. Draft comments in the TeX indicate that "Script > Family" as a predictor of transfer (this is from the figure plan and needs confirmation in the final text).
  - Capacity law: L(K,N,D_t) = L_inf + A·K^phi/N^alpha + B·K^psi/D_t^beta, R^2 ≥ 0.87, with phi=0.11 and psi=-0.04, i.e., a mild capacity-driven curse with positive transfer.
  - Scale effects: |dS/dlogN| > |dS/dlogD|, so model size helps more than data. Expanding coverage K -> rK at iso-loss needs compute C·r^0.97.
  - Sampling: uniform across languages.
  - Source: [arXiv](https://arxiv.org/abs/2510.22037)
- **He et al. (arXiv 2410.12883, ICLR 2025)** [verified this session from local TeX]
  - Hypothesis: each language family's test loss depends only on its own sampling ratio, independent of the rest of the mixture.
  - Fit: a power law in data, model size and sampling ratio gives optimal sampling ratios.
  - Scale: 100+ models, 23 languages, 5 families. Ratios derived at 85M transfer to 1.2B.
  - Source: [arXiv](https://arxiv.org/abs/2410.12883)
- **Chang et al., "When Is Multilinguality a Curse?" (EMNLP 2024, arXiv 2311.09205)** [verified this session, snippet]
  - Scale: 10,000+ models over 250 languages (a review cites 252).
  - Findings: moderate multilingual data helps low-resource languages, while high-resource languages consistently do worse in multilingual setups. The harm grows with data size and is attributed to limited capacity.
  - Conclusion: massively multilingual pretraining "may not be optimal for any of the languages involved".
  - Source: [arXiv](https://arxiv.org/pdf/2311.09205)
- **Goldfish (Chang, Arnett et al., arXiv 2408.10441, LREC 2026)** [verified this session, snippet]
  - Setup: 125M monolingual models for 350 languages, trained on ≤1GB each.
  - Wins: they beat XGLM 4.5B and BLOOM 7.1B on FLORES perplexity and on a grammaticality benchmark. The large models are worse than bigrams for many languages.
  - Loss: they still underperform large multilingual models on reasoning.
  - Sources: [arXiv](https://arxiv.org/pdf/2408.10441), [LREC 2026](https://preview.aclanthology.org/ingest-lrec/2026.lrec-main.300/)
- **X-ELM (Blevins et al., EMNLP 2024, arXiv 2401.10440)** [verified this session]
  - Method: Branch-Train-Merge-style experts, trained independently on typologically clustered subsets.
  - Result: at the same compute, it beats a jointly trained multilingual model on all 16 languages, and the gains transfer downstream.
  - Extras: new experts can be added without catastrophic forgetting, and training is asynchronous.
  - Sources: [arXiv](https://arxiv.org/abs/2401.10440v2), [project page](https://nlp.cs.washington.edu/xl-elm)
- **X-MOD (Pfeiffer et al., NAACL 2022, arXiv 2205.06266)** [prior knowledge, not re-fetched]
  - Method: language-specific modular FFN/adapter components are present **from pretraining** in an encoder.
  - Scale: about 81 languages.
  - Results: mitigates negative interference, keeps per-language performance as languages are added, and allows post-hoc addition of languages.
  - Source: [arXiv](https://arxiv.org/abs/2205.06266)
- **Branch-Train-Merge (arXiv 2208.03306) and Branch-Train-MiX (Meta, arXiv 2403.07816)** [prior knowledge, not re-fetched]
  - BTM: independently trained domain experts, ensembled at inference.
  - BTX: upcycles branched dense experts into MoE FFNs with a learned router, then fine-tunes.
  - Both were designed for domains, but DMoE uses BTX as its multilingual baseline (see Q1).
  - Sources: [BTM](https://arxiv.org/abs/2208.03306), [BTX](https://arxiv.org/abs/2403.07816)
- **Language-family MoE for medical LLMs ("Efficiently Democratizing Medical LLMs for 50 Languages via a Mixture of Language Family Experts", arXiv 2410.10626)** [prior knowledge, not re-fetched]
  - Method: post-hoc family experts, with a reported "spread out in the end" pattern: language-specific routing appears in later layers.
  - Source: [arXiv](https://arxiv.org/abs/2410.10626)

### Inferences
- ATLAS phi=0.11 is a dense-model exponent. Stage 1's 83% penalty reduction with 32 experts suggests that MoE lowers the effective phi, i.e., stored (total) parameters absorb the K-dependent capacity term.
- A natural thesis-relevant extension is a modified law in which the capacity term depends on total parameters, or on expert count E, rather than on active N: K^phi/(N_act^alpha · E^gamma). This would connect Stage 1 to ATLAS.
- Modular or BTX-style methods are the cheapest to implement in Megatron:
  - branch dense family models;
  - upcycle them via Megatron-Core MoE upcycling into a family-expert MoE;
  - continue training with a learned router.
- Risk: at 500+ languages, branching per family (about 100+ families) is impractical, so experts must group families or scripts.
- Goldfish implies a minimum per-language capacity floor. Small multilingual models need either conditional capacity (experts, memory) or a much larger vocabulary or embedding share for the long tail.

### Gaps
- I found no published modular or BTX-style method evaluated at ≥500 languages with pretraining from scratch.
- I did not retrieve exact X-ELM perplexity deltas or X-MOD numbers.
- ATLAS's MoE-specific capacity results, if any, were not checked.

## Q3. Memory layers (PKM, Memory Layers at Scale, PEER, UltraMem/V2, Engram)

### Takeaway
Memory and lookup layers are now competitive with MoE at matched compute and parameters, and their biggest gains are on factual or knowledge tasks (Meta) or, for Engram, reasoning and code. None of these papers evaluates multilingual or long-tail-language benefit. Using memory capacity as language-specific knowledge or lexical storage for 500+ languages is unexplored and fits a small-LM regime well: memory adds stored parameters without FLOPs, exactly the axis that cuts the curse in Stage 1.

### Cited Findings
- **Product-Key Memory (Lample et al., NeurIPS 2019, arXiv 1907.05242)** [verified this session]
  - Adds up to about 1B parameters with negligible compute, using exact fast nearest-neighbor lookup via product keys.
  - A 12-layer model with memory beats a 24-layer baseline and is twice as fast at inference.
  - Code was released in facebookresearch/XLM.
  - Source: [arXiv](https://arxiv.org/pdf/1907.05242)
- **Memory Layers at Scale (Berges et al., Meta FAIR, arXiv 2412.09764, ICML 2025)** [verified this session]
  - Results: trainable key-value lookup layers beat dense models with more than 2x the compute, and beat MoE matched on both compute and parameters. Gains are largest on factual tasks.
  - Scale: up to 128B memory parameters, 1T tokens, base models up to 8B.
  - Sources: [arXiv](https://arxiv.org/pdf/2412.09764), [PMLR](https://proceedings.mlr.press/v267/berges25a.html)
- **UltraMemV2 (ByteDance Seed, arXiv 2508.18756, ICLR 2026)** [verified this session]
  - Motivation: UltraMem v1 matched only 2-expert MoE.
  - Changes: five improvements, including memory in every block, single linear value projections and a rebalanced memory/FFN compute ratio.
  - Results: parity with 8-expert MoE at the same compute and parameters, with much lower memory access. +1.6 on long-context memorization, +6.2 on multi-round memorization, +7.9 on in-context learning.
  - Scale: up to 120B total / 2.5B active.
  - Claim: activation density matters more than total sparse parameter count.
  - Source: [arXiv](https://arxiv.org/pdf/2508.18756)
- **Engram, "Conditional Memory via Scalable Lookup" (DeepSeek-AI & PKU, arXiv 2601.07372, Jan 2026)** [verified this session]
  - Mechanism: modernized hashed N-gram embeddings give O(1) lookup, a "new axis of sparsity" alongside MoE.
  - Allocation: a U-shaped scaling law governs the MoE-compute vs static-memory allocation.
  - Scale: 27B parameters, beating an iso-parameter, iso-FLOPs MoE.
  - Gains: MMLU +3.4, CMMLU +4.0, BBH +5.0, ARC-C +3.7, HumanEval +3.0, MATH +2.4; Multi-Query NIAH 84.2 -> 97.0.
  - Claimed effects: Engram relieves early layers from static reconstruction. Deterministic addressing allows prefetch from host memory. A follow-up (arXiv 2603.10087) studies offloading to CXL.
  - Sources: [arXiv](https://arxiv.org/html/2601.07372v1), [offload follow-up](https://arxiv.org/pdf/2603.10087)
- **PEER, "Mixture of A Million Experts" (He, Google DeepMind, arXiv 2407.04153)** [prior knowledge, not re-fetched]
  - Mechanism: product-key retrieval over 1M+ tiny (single-neuron MLP) experts.
  - Reported: a better compute-performance trade-off than dense FFN and coarse MoE at iso-FLOP.
  - Source: [arXiv](https://arxiv.org/abs/2407.04153)
- **Search negative** [verified this session]: a search for 2025 multilingual or language-specific memory-layer work returned nothing relevant.

### Inferences
- Engram's hashed N-gram lookup is effectively a large, sparse, token-sequence-keyed table. For 500+ languages with many scripts and agglutinative morphology, N-gram memory could store language-specific lexical and morphological patterns that otherwise compete for early-layer capacity.
  - Both Bandarkar et al. and the 2605.29714 study place language-specific processing in early and late layers.
  - This is a testable hypothesis: Engram or memory placed in early layers would disproportionately help low-resource or long-tail languages.
- Implementability in Megatron-style training is the main risk:
  - Megatron-Core has no native PKM, UltraMem or Engram layer (to my knowledge; not verified this session).
  - Large tables need embedding-style sharding (tensor or row-parallel), sparse-gradient optimizer handling and custom fused lookup kernels.
  - Memory Layers at Scale and the Engram GitHub release provide reference kernels.
  - Engram's deterministic hashing is simpler to shard than PKM's learned keys.
- A small-LM study can test "memory capacity per language" cheaply. Two options:
  - fix active FLOPs and sweep memory size against the number of languages K;
  - measure whether the ATLAS phi term shrinks, compared with the expert-count sweep from Stage 1.

### Gaps
- No source found evaluates memory layers, PEER, UltraMem or Engram on multilingual or low-resource-language benchmarks.
- I did not get Engram's optimal memory fraction (the U-shape minimum), and I did not get Meta's exact factual-QA deltas.

## Q4. Parameter sharing and capacity: stored vs active parameters, vocabulary capacity, embeddings

### Takeaway
Evidence consistently points to stored or sparse parameters (experts, memory, vocabulary/embeddings) as the cheap lever against the curse. Model size helps more than data (ATLAS). MoE and memory beat dense at iso-FLOP. Vocabulary is a hidden bottleneck: about 250K tokens shared over 100+ languages leaves only a few thousand tokens per language. UltraMemV2's caveat is that activation density still matters more than raw sparse count, so for 500+ languages both need tuning together.

### Cited Findings
- **XLM-V (Meta, EMNLP 2023, arXiv 2301.10472)** [verified this session]
  - Problem: about 250K-token vocabularies spread across 100+ languages give only a few thousand unique tokens per language.
  - Method: a 1M-token vocabulary that de-emphasizes sharing between lexically distant languages and allocates capacity per language.
  - Results: shorter, more meaningful tokenizations. +11.2% absolute on MasakhaNER and +5.8% on AmericasNLI over XLM-R.
  - Source: [arXiv](https://arxiv.org/pdf/2301.10472)
- **ACL 2026 Findings paper (2026.findings-acl.1588)** [verified this session, abstract only]: vocabulary-expansion scaling laws are "unverified in low-resource settings". Vocabulary sizes are chosen arbitrarily, trading over-segmentation against instability from sparsely trained tokens. Source: [ACL Anthology](https://aclanthology.org/2026.findings-acl.1588.pdf)
- **ATLAS** [verified this session]: |dS/dlogN| > |dS/dlogD|, so capacity (N) is the main mitigator of the K-penalty. Source: [arXiv](https://arxiv.org/abs/2510.22037)
- **UltraMemV2** [verified this session]: activation density matters more than total sparse parameters. Source: [arXiv](https://arxiv.org/pdf/2508.18756)
- **MoE-LPR** [verified this session]: increases total parameters at constant inference cost for language expansion. Source: [arXiv](https://arxiv.org/pdf/2408.11396)
- **Over-Tokenized Transformer (Huang et al., ByteDance, arXiv 2501.16975)** [prior knowledge, not re-fetched]: scaling the *input* vocabulary with multi-gram embeddings gives a log-linear loss improvement. It is the dense precursor of the Engram-style lookup. Source: [arXiv](https://arxiv.org/abs/2501.16975)

### Inferences
- For a small LM at 500+ languages, embedding and vocabulary parameters can be a large share of the total. Decoupled input embeddings (large, sparse) vs output softmax (smaller or tied) are a further, underexplored axis.
- In Megatron, the vocabulary is tensor-parallel-sharded. A large input vocabulary or N-gram table scales well under tensor parallelism, but untied large output softmaxes cost FLOPs.
- For fairness, the study should report stored vs active vs embedding parameters separately. Otherwise MoE, memory and vocabulary interventions confound each other.

### Gaps
- I found no 2025-2026 paper that jointly sweeps vocabulary size × number of languages × MoE experts.
- There are no per-language vocabulary-allocation laws for 500+ languages.

## Q5. 2025-2026 systems for 500-1000+ languages

### Takeaway
Current 500+-language systems (Apertus, EMMA-500, Glot500, MaLA, Omnilingual) win mainly through data and coverage, not architecture: they are dense models, continually pretrained or trained from scratch with standard Transformers. No massively multilingual (500+) LLM I found uses language-aware MoE or memory as its core capacity mechanism. That supports a novelty niche for sparse or conditional architectures at pretraining scale.

### Cited Findings
- **Apertus (Swiss AI, arXiv 2509.14233, Sep 2025)** [verified this session via secondary summaries; verify against the PDF]
  - Data: about 15T tokens over 1800+ languages (model listings say 1811), with about 40% non-English pretraining data.
  - Architecture: dense 8B and 70B models with xIELU activation, QK-Norm, AdEMAMix, WSD schedule and Goldfish loss (2% of tokens masked using a 50-token hash context, to curb memorization).
  - Ablation: at 1.5B and 3B, this recipe matched baseline loss with 30-40% fewer tokens than a Llama-style baseline.
  - Sources: [alphaXiv](https://www.alphaxiv.org/abs/2509.14233v1), [summary](https://www.themoonlight.io/en/review/apertus-democratizing-open-and-compliant-llms-for-global-language-environments)
- **EMMA-500 (arXiv 2409.17892)** [verified this session]
  - Data: the MaLA corpus covers 939 languages, and 546 are used for training.
  - Method: continual pretraining of a dense Llama 2 7B model.
  - Results: reports gains for underrepresented languages and introduces the PolyWrite benchmark.
  - Source: [arXiv](https://arxiv.org/html/2409.17892v2)
- **Glot500 (Imani et al., ACL 2023)** [verified this session, partly]
  - Method: continual pretraining of XLM-R with vocabulary extension.
  - Corpus: Glot500-c covers about 534 languages; the "511" figure could not be confirmed this session.
  - The canonical URL is [arXiv 2305.12182](https://arxiv.org/abs/2305.12182) [prior knowledge].
- **MaLA-500 (arXiv 2401.13303)** [prior knowledge, not re-fetched]: Llama 2 7B continually pretrained with vocabulary extension and LoRA over about 534 languages. Source: [arXiv](https://arxiv.org/abs/2401.13303)
- **Omnilingual ASR (Meta, Nov 2025)** [prior knowledge, not re-fetched]: speech recognition for 1600+ languages using a scaled wav2vec 2.0 encoder plus LLM-style decoder with in-context extension to new languages. It is not a text-LM architecture, but it shows that dense scale plus in-context adaptation is the dominant recipe. Link not verified this session.

### Inferences
- The 500+ language frontier is data-led and dense, while the architectural literature (routing, memory, modular) is mostly at 16-128 languages or in CPT/post-hoc settings. The intersection is open: sparse, conditional or memory architectures pretrained from scratch at 200-1000 languages with fair matched comparisons.
- Candidate niche experiments for this repository, at Stage 1 scale:
  1. Family- or script-biased routing in early and late layers only, with a learned shared router in the middle layers, vs vanilla Top-k at E ∈ {8, 32, 64}, at K = 200 -> 500.
  2. An Engram- or PKM-style memory in early layers, swept against K.
  3. Fitting an ATLAS-style law with the capacity term expressed in total, expert or memory parameters.

### Gaps
- I did not verify the Apertus architecture details or any MoE variant against the primary PDF.
- I did not retrieve Omnilingual's primary source.
- I found no 2026 paper proposing an architecture specifically designed for 1000+ language text LMs.
