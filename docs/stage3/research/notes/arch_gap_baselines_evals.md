# Research gap, strongest baselines, and discriminative evaluation for small (~1-3B active, <10B total) massively multilingual (500+ language) open models (as of Oct 2026)

Scope note: about 20 search/fetch calls. Several primary PDFs (OMT, Apertus, EMMA-500 Gen 2) were only partly read because they are 190k to 360k characters long. Numbers marked "[not re-verified]" come from background knowledge and were not confirmed this session; they are listed only under Inferences or Gaps.

## Q1. Strongest current small massively multilingual models and their long-tail scores

### Takeaway
No open model under 10B params is both a strong general LM and strong at generating text for 500+ languages. The small models that score highest on general multilingual benchmarks (Qwen3.5-4B, Gemma 3 4B, Tiny Aya 3.35B) cover about 70 to 140 languages. The models with the widest coverage are either MT-only (OMT-NLLB, NLLB-200, MADLAD-400) or 7-8B continual-pretraining adaptations (EMMA-500, MaLA-500, Apertus-8B) whose long-tail generation quality is weak or not reported.

### Cited Findings
**Tiny Aya (Cohere, Mar 2026). The strongest new small multilingual generalist.**
- 3.35B params (2.8B non-embedding, 0.5B embedding), 36 layers, 8K context, trained on 6T tokens. It covers about 70 languages in 5 regions; the African set is amh, hau, ibo, mlg, sna, swa, wol, xho, yor, zul. Its 262k-vocab tokenizer was trained on 50GB of FineWeb-2 — [Tiny Aya tech report, arXiv 2603.11510](https://arxiv.org/html/2603.11510)
- Generative MT, Tiny Aya Global vs Gemma3-4B / Qwen3-4B / Qwen3.5-4B / Ministral-3B / SmolLM3-3B — [arXiv 2603.11510](https://arxiv.org/html/2603.11510):
  - FLORES chrF: 43.5 / 38.9 / 30.5 / 36.1 / 32.0 / 16.8
  - WMT24++ chrF: 46.0 / 41.9 / 32.9 / 40.1 / 31.5 / 18.4
- Discriminative tasks, same model order — [arXiv 2603.11510](https://arxiv.org/html/2603.11510):
  - Global-MMLU: 44.9 / 45.3 / 49.3 / 54.8 / 46.8 / 37.2
  - INCLUDE: 45.1 / 48.9 / 52.2 / 56.9 / 52.6 / 39.4
  - Global PIQA: 68.3 / 70.8 / 74.6 / 79.3 / 70.7 / 63.2
  - So Tiny Aya wins on translation but not on knowledge tasks.
- Tiny Aya beats Gemma3-4B on 46 of 55 WMT24++ languages. Against TranslateGemma-4B it wins only 27 of 66 FLORES languages and 12 of 55 WMT24++ languages — [arXiv 2603.11510](https://arxiv.org/html/2603.11510)
- On the African subset of GlobalMGSM, Tiny Aya scores 39.2%, vs 20.9% for Qwen3.5-4B, 17.6% for Gemma3-4B and 6.25% for Qwen3-4B. Small general models collapse on African languages — [arXiv 2603.11510](https://arxiv.org/html/2603.11510)
- Region-specialized variants gain about +5.5 chrF over Global for South Asia and +1.7 for Africa — [arXiv 2603.11510](https://arxiv.org/html/2603.11510)

**TranslateGemma (Google, Jan 2026). The strongest small LLM-MT baseline in its covered languages.**
- 4B, 12B and 27B sizes on Gemma 3, trained with SFT on synthetic plus human parallel data, then RL with MetricX-QE and AutoMQM rewards. Evaluated on WMT24++ with 55 languages — [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/translategemma/); [hyper.ai summary of arXiv 2601.09012](https://hyper.ai/papers/2601.09012)
- WMT24++ MetricX (lower is better) drops from 6.97 to 5.32 for 4B, 4.86 to 3.60 for 12B and 4.04 to 3.09 for 27B. TranslateGemma-4B is roughly as good as base Gemma 3 12B. These figures come from secondary summaries, and one summary (Moonlight) gives conflicting numbers — [hyper.ai](https://hyper.ai/papers/2601.09012); [Moonlight review](https://www.themoonlight.io/en/review/translategemma-technical-report)

**Meta Omnilingual MT (OMT, Mar 2026). The new long-tail MT state of the art.**
- It is "the first MT system supporting more than 1,600 languages." There are two families:
  - OMT-LLaMA: decoder-only, built on LLaMA 3, 1B to 8B.
  - OMT-NLLB: encoder-decoder at NLLB size, described as 3B in one summary.
  - Both use a shared 256K vocabulary — [arXiv 2603.16309](https://arxiv.org/html/2603.16309); [Meta publication page](https://ai.meta.com/research/publications/omnilingual-mt-machine-translation-for-1600-languages/); [ArXivIQ summary](https://arxiviq.substack.com/p/omnilingual-mt-machine-translation)
- Coverage and the generation bottleneck:
  - The abstract says prior systems reach about 200 target-side languages.
  - OMT raises the number of languages "understood sufficiently well" from about 200 to more than 400.
  - Translation from 1,600 languages and into about 1,200 languages is "non-trivial."
  - "All our 1B to 8B parameter models match or exceed the MT performance of a 70B LLM baseline" — [arXiv 2603.16309](https://arxiv.org/abs/2603.16309)
- The generation bottleneck in numbers (chrF++, En→XX vs XX→En) — [arXiv 2603.16309](https://arxiv.org/html/2603.16309):
  - FLORES+ high-resource: 44.68 vs 56.96.
  - FLORES+ very-low-resource: 19.97 vs 38.21.
  - LLaMA 3.2 1B over all languages: 17.80 vs 35.92 with the 128K tokenizer, and 22.50 vs 38.67 after extending to 256K. That is +26% relative out-of-English from the tokenizer alone.
- Small specialized beats large general:
  - OMT-LLaMA 8B scores 39.83 chrF++ / 0.57 xCOMET / 7.24 MetricX, vs LLaMA3 70B at 32.67 / 0.54 / 9.95 (RAG setting).
  - With RAG the scores are 42.13 vs 36.18.
  - OMT-NLLB on FLORES+ scores 50.92 chrF++ / 0.66 xCOMET — [arXiv 2603.16309](https://arxiv.org/html/2603.16309)
- After post-training (CP4 base), FLORES+ xCOMET is 0.735 into English and 0.523 out of English. On the FLORES+ "hard" subset it is only 0.376 and 0.231 — [arXiv 2603.16309](https://arxiv.org/html/2603.16309)
- Training data and new eval assets — [arXiv 2603.16309](https://arxiv.org/html/2603.16309):
  - Bible: about 600M sentences in about 1,600 languages.
  - PanLex: about 2B entries in about 1,000 languages.
  - CC-2000-Web: about 20M sentences in more than 2,000 languages.
  - Back-translation: about 135M sentences in more than 2,000 languages.
  - Monolingual data is capped at 50K documents per language.
  - New eval assets: BOUQuET (275 languages), MeDLEy (108 extremely low-resource languages), Met-BOUQuET (161 directions), BLASER 3 QE and OmniTOX.
- Resource tiers by parallel documents — [arXiv 2603.16309](https://arxiv.org/html/2603.16309):
  - High: more than 50M.
  - Mid: more than 1M. The NLLB threshold, where quality shifts visibly.
  - Low: 40K to 1M.
  - Extremely low: 1K to 40K.
  - Zero: below 1K.
- Meta itself cautions: "we remain far from completely 'solving' machine translation for the long tail of languages." The human evaluation covered only 57 directions — [Slator](https://slator.com/?p=112857)

**Apertus (Swiss AI, Sep 2025). The widest-coverage open general LM.**
- 8B and 70B models trained on 15T tokens from FineWeb-2 covering 1,811 languages, with about 40% non-English data. Post-training covers 149 languages. The tokenizer is Mistral-Nemo tekken with 131k vocab, chosen for the lowest cross-language Gini of tokenization cost — [Apertus tech report, arXiv 2509.14233](https://arxiv.org/html/2509.14233)
- Base-model scores, Apertus-8B vs SmolLM3-3B vs EuroLLM-9B vs Llama3.1-8B vs Qwen2.5-7B — [arXiv 2509.14233](https://arxiv.org/html/2509.14233):
  - XNLI: 45.2 / 40.5 / 41.5 / 45.3 / 43.3
  - XCOPA: 66.5 / 58.2 / 61.1 / 61.8 / 61.7
  - Global-MMLU: 55.3 / 48.5 / 46.6 / 52.1 / 60.3
  - INCLUDE V1: 54.8 / 39.0 / 43.0 / 48.8 / 53.9
- The report gives no Belebele, FLORES or long-tail (>200 language) evaluation in the parts read. Its low-resource MT evidence is Romansh: Apertus-8B-Instruct scores 23.0 / 41.3 BLEU (de→rm / rm→de) vs Llama-3.3-70B-Instruct at 21.6 / 35.6 — [arXiv 2509.14233](https://arxiv.org/html/2509.14233)
- Instruct-model Global-MMLU: Apertus-8B-Inst 55.7, Qwen3-8B 64.0, Gemma-3-12b-it 69.6, SmolLM3-3B 51.2, EuroLLM-9B-Inst 52.0 — [arXiv 2509.14233](https://arxiv.org/html/2509.14233)

**EMMA-500 / MaLA-500 / Glot500 (continual-pretraining adaptations).**
- MaLA-500 adapts Llama 2 7B to more than 500 languages — [arXiv 2401.13303](https://arxiv.org/pdf/2401.13303)
- EMMA-500 continues pretraining Llama 2 7B on 546 languages, with more than 100B whitespace tokens in the MaLA corpus. It claims the best results among compared baselines on Flores200, Glot500-c and PBC — [arXiv 2409.17892](https://arxiv.org/html/2409.17892)
- EMMA-500 Gen 2 (Llama 3 / 3.1 8B, mono vs bilingual CPT across about 500 languages) gives inconsistent gains — [arXiv 2506.00469](https://arxiv.org/html/2506.00469v2):
  - SIB-200: 62.07% for the best variant, only +0.65 over its backbone. Other variants fall to 39.40% and 26.16%.
  - Taxi-1500: about 25%.
- Glot500-m is an encoder (XLM-R style) for 511 languages — [arXiv 2305.12182](https://arxiv.org/html/2305.12182v2)

**Goldfish (small monolingual models).**
- Up to 125M params per language, for 350 languages; v2 describes more than 1,000 models. Training data is capped at 1GB per language, about 2B English-equivalent tokens — [arXiv 2408.10441](https://arxiv.org/html/2408.10441v2); [LREC 2026](https://aclanthology.org/2026.lrec-1.300/)
- Large multilingual models do worse than bigram models on FLORES perplexity for 24% of languages (XGLM 4.5B) and 43% (BLOOM 7.1B) — [arXiv 2408.10441](https://arxiv.org/html/2408.10441v2)
- Goldfish beat BLOOM, XGLM and MaLA-500 on FLORES perplexity for 98 of 204 languages despite being more than 10x smaller. They underperform on reasoning benchmarks — [arXiv 2408.10441](https://arxiv.org/pdf/2408.10441v1)

**NLLB-200 / older MT baselines.**
- NLLB-200 averages 35.4 chrF++ on zero-shot pairs vs 39.5 on supervised pairs — [NLLB paper, arXiv 2207.04672](https://arxiv.org/pdf/2207.04672)
- GPT-3.5 lost to traditional MT baselines (NLLB) on 84.1% of FLORES-200 languages evaluated. This is an older (2023) result — [Robinson et al., arXiv 2309.07423](https://ar5iv.labs.arxiv.org/html/2309.07423)
- A 2025 study of small LLMs on all 200 FLORES-200 languages finds "smaller, portable LLMs … exhibit weaker performance on LRL tasks." Distilling from a teacher raised English→Luxembourgish LLM-judge scores for Llama-3.2-3B from 0.36 to 0.89 — [arXiv 2503.24102](https://arxiv.org/html/2503.24102v1)

### Inferences
- In practice, the baseline set for a 500+ language small-model claim has four parts:
  - For general multilingual LM: Qwen3.5-4B, Gemma 3 4B and Tiny Aya 3.35B (about 70 to 140 languages), plus Apertus-8B (1,811 languages in pretraining) as the widest-coverage fully open LM.
  - For long-tail MT: OMT-LLaMA 1B/3B and OMT-NLLB, plus NLLB-200 3.3B and MADLAD-400 3B/7B as the older baseline.
  - For per-language LM quality: Goldfish.
  - For adaptation recipes: EMMA-500.
- Tiny Aya shows that tokenizer choice plus region-aware data, at 3.35B params, can beat Gemma3-4B on generative MT while trailing it on knowledge tasks. This mirrors the prior study's finding that knowledge benchmarks are not where a small multilingual architecture can win.
- The OMT tokenizer result (+26% relative En→XX chrF++ at 1B from a bigger vocabulary) suggests that tokenization and the embedding budget are first-order levers at small scale, before any architecture change.

### Gaps
- I did not obtain from primary sources:
  - per-language FLORES chrF++ or Belebele numbers for Gemma 3 1B/4B, Gemma 3n, Qwen3-1.7B, Qwen3.5 small, SmolLM3, EuroLLM, Aya Expanse/Vision, MADLAD-400 3B/7B, Seed-X, Hunyuan-MT or TowerPlus;
  - OMT-LLaMA 1B/3B results vs NLLB-200 3.3B (the paper is 356k characters; the remaining sections were not read);
  - the EMMA-500 Gen 2 FLORES and Belebele tables.
- Background knowledge [not re-verified]:
  - MADLAD-400 covers 419 languages (one secondary guide, insiderllm.com, also says so).
  - Gemma 3 claims support for 140+ languages; Qwen3 claims 119.
  - Seed-X (7B) and Hunyuan-MT-7B target about 28 to 33 languages, so they are not long-tail baselines.
  - Google's SMOL dataset (2025) adds professionally translated data for about 100+ low-resource languages.
- I found no 2026 open small model that pretrains from scratch on 500+ languages and reports long-tail results. Apertus is the closest, but at 8B and with little long-tail reporting.

## Q2. Where exactly they fail (coverage, long-tail FLORES+, Belebele, tokenizer fertility)

### Takeaway
They fail in three measurable places:
1. Generating text into the long tail: En→XX chrF++ is about half of XX→En for very-low-resource languages.
2. Per-language LM quality: big multilingual LMs lose to bigrams or 125M monolingual models on 24% to 50% of FLORES languages.
3. Tokenizer disparity on non-Latin scripts, which hits small models hardest.

Knowledge and reasoning tasks also degrade, but at small scale they sit near chance and do not separate models.

### Cited Findings
- Generation bottleneck: very-low-resource En→XX scores 19.97 chrF++ vs 38.21 for XX→En (FLORES+). On the FLORES+ hard subset, xCOMET out of English is 0.231 — [arXiv 2603.16309](https://arxiv.org/html/2603.16309)
- Coverage is concentrated: about 200 target languages before OMT, and more than 400 "understood sufficiently well" after it — [arXiv 2603.16309](https://arxiv.org/abs/2603.16309)
- Perplexity failure: 24% of FLORES languages for XGLM-4.5B and 43% for BLOOM-7.1B do worse than bigram models. Goldfish beat MaLA-500, BLOOM and XGLM on 98 of 204 languages — [arXiv 2408.10441](https://arxiv.org/html/2408.10441v2)
- African-language collapse of small general LLMs on GlobalMGSM-African: Qwen3-4B 6.25%, Gemma3-4B 17.6%, Qwen3.5-4B 20.9% vs Tiny Aya 39.2% — [arXiv 2603.11510](https://arxiv.org/html/2603.11510)
- SmolLM3-3B, which is English/European-centric, reaches only 16.8 FLORES chrF vs 43.5 for Tiny Aya. In the Tiny Aya paper it has the highest tokens-per-character on non-Latin scripts. Tiny Aya's 262k tokenizer gains most on Khmer, Telugu, Gujarati and Ge'ez — [arXiv 2603.11510](https://arxiv.org/html/2603.11510)
- Apertus chose its tokenizer from fertility, compression, vocab use and Gini across 55 FLORES+ languages. Mistral-Nemo had the lowest Gini; Gemma-2's 256k tokenizer had similar fertility — [arXiv 2509.14233](https://arxiv.org/html/2509.14233)
- Continual pretraining across 500+ languages does not reliably improve classification: EMMA-500 Gen 2 SIB-200 ranges from 26% to 62% depending on variant — [arXiv 2506.00469](https://arxiv.org/html/2506.00469v2)

### Inferences
- The most defensible failure for a new architecture to target is per-language LM quality and generation in languages 200 to 500+. This covers languages with under 1M parallel documents and only Bible/PanLex-scale data. Current small generalists do not cover them, and MT specialists do not give general LM ability.
- The tokenizer and vocabulary budget is a confound that must be controlled for (see Q5). Otherwise a "new architecture" win may just be a tokenizer win.

### Gaps
- I found no source with a per-language Belebele table for small (≤4B) models across all 122 Belebele variants this session.
- I found no quantitative fertility table across more than 500 languages for Gemma 3 / Qwen3 / Tiny Aya tokenizers.

## Q3. Which evaluation suites are discriminative at small scale (~1B active, 50-500B tokens)?

### Takeaway
At small scale, the discriminative signals are:
- bits-per-byte / perplexity on held-out multilingual text (FLORES+, Glot500-c, Bible/PBC, MaLA);
- generative MT chrF++ / xCOMET on FLORES+, BOUQuET and MeDLEy;
- grammatical minimal pairs (MultiBLiMP);
- topic classification (SIB-200, Taxi1500) under few-shot or probing setups.

Knowledge suites such as Global-MMLU and INCLUDE sit near chance below about 3B and should be avoided as headline evaluations. Belebele has only moderate early-training monotonicity.

### Cited Findings
- The FineWeb2/FineTasks protocol selects tasks by four early-signal criteria: monotonicity, signal-to-noise, non-randomness and ordering consistency. On Russian, Belebele monotonicity is only 0.44 vs 0.88 for Okapi ARC — [FineWeb2, arXiv 2506.20920](https://arxiv.org/html/2506.20920v1); [FineTasks blog](https://huggingfacefw-blogpost-fine-tasks.hf.space/)
- FineTasks warns that many non-English benchmarks are machine-translated, and some are "unsuitable for early pre-training evaluation due to … too high difficulty resulting in random scores" — [FineTasks blog](https://huggingfacefw-blogpost-fine-tasks.hf.space/)
- MultiBLiMP 1.0 (TACL 2026) has 101 languages and more than 128k subject-verb-agreement minimal pairs, with 42 LLMs evaluated. Performance tracks model size and language frequency. Small Goldfish models are significantly best on about 14 low-resource languages (Welsh, Icelandic, Faroese, Wolof, ...), which makes the benchmark sensitive to per-language LM quality — [arXiv 2504.02768](https://arxiv.org/html/2504.02768v2); [TACL](https://aclanthology.org/2026.tacl-1.10.pdf)
- FLORES perplexity scored on the second half of each sentence given the first half removes the language-ID penalty for multilingual models. This is a fair cross-model LM metric — [arXiv 2408.10441](https://arxiv.org/html/2408.10441v2)
- Global-MMLU for small models: SmolLM3-3B scores 37.2 to 48.5 and Tiny Aya 44.9 — [arXiv 2603.11510](https://arxiv.org/html/2603.11510); [arXiv 2509.14233](https://arxiv.org/html/2509.14233). These are 3-4B models trained on trillions of tokens; a 1B model trained on 69B tokens will be far closer to the 25% chance level.
- Taxi-1500 scores about 25% even for 8B EMMA models, which is weakly discriminative — [arXiv 2506.00469](https://arxiv.org/html/2506.00469v2)
- New MT evaluation assets with long-tail coverage — [arXiv 2603.16309](https://arxiv.org/html/2603.16309):
  - BOUQuET: 275 languages.
  - MeDLEy: 108 extremely low-resource languages.
  - Bible-based English-to-1,560-language evaluation.
  - BLASER 3 QE for reference-free scoring.

### Inferences
- Recommended small-scale suite, in rough order of discriminative power:
  1. Bits-per-byte (tokenizer-agnostic) on held-out FLORES+ devtest, Glot500-c/MaLA test splits and Bible/PBC for 500+ languages, with a per-language-tier breakdown.
  2. Few-shot or fine-tuned MT chrF++ on FLORES+ and BOUQuET, focusing on the En→XX direction.
  3. MultiBLiMP.
  4. SIB-200 (205 languages, 7 classes) with few-shot prompting or a linear probe.
  5. Belebele only as a secondary signal.
- Treat Global-MMLU, INCLUDE, MGSM, ECLeKTic and similar suites as "expected at chance" at about 1B active / under 100B tokens. This agrees with the prior internal finding that knowledge benchmarks are near chance.

### Gaps
- I found no published monotonicity or SNR analysis for SIB-200, Taxi1500, GlotEval, MuBench or MultiBLiMP at 1B / 50-500B-token scale.
- Belebele per-model small-scale numbers were not retrieved.
- GlotEval, MuBench, ECLeKTic, MEGA and XTREME were not examined in sources this session.

## Q4. Is there a clear open niche?

### Takeaway
Yes. No open small model (≤3B active) has been shown to be both:
- a competitive general LM across 500+ languages, measured by per-language BPB vs Goldfish and Apertus; and
- competitive at long-tail generation or MT, measured against NLLB-200 3.3B or OMT-LLaMA 1B/3B.

The closest systems each cover only one side. OMT is MT-specialized, Tiny Aya covers about 70 languages, Apertus is 8B with little long-tail reporting, and EMMA-500 is 7-8B continual pretraining with inconsistent gains.

### Cited Findings
- OMT-LLaMA models from 1B to 8B are MT-specialized (SFT plus RL for translation), not general LMs — [arXiv 2603.16309](https://arxiv.org/html/2603.16309)
- Tiny Aya covers about 70 languages — [arXiv 2603.11510](https://arxiv.org/html/2603.11510)
- Apertus pretrains on 1,811 languages, but the report's multilingual evaluation centres on XNLI, XCOPA, Global-MMLU and INCLUDE. Low-resource MT is shown for Romansh only — [arXiv 2509.14233](https://arxiv.org/html/2509.14233)
- Goldfish per-language models beat 7B multilingual models on perplexity for about half of FLORES languages. "Curse of multilinguality" capacity sharing is therefore still unsolved for the long tail — [arXiv 2408.10441](https://arxiv.org/html/2408.10441v2)

### Inferences
Candidate research objectives for a tailored architecture, such as language-routed or fine-grained MoE, or language-specific embeddings or adapters inside pretraining:

1. **Long-tail LM quality (BPB) across 500+ languages.**
   - Target: beat Goldfish (per-language) and a dense model with the same active params on per-language BPB for languages ranked 200 to 500+, without losing on the top 50.
   - Why the gap is real: there are 98 of 204 Goldfish wins, plus the 24% to 43% "worse than bigram" rates.
   - Measured by: tokenizer-agnostic BPB on FLORES+, Glot500-c and PBC. This is the most discriminative at small scale and the most natural fit for MoE capacity-per-language arguments.
2. **Generation into low-resource languages (En→XX MT / generation bottleneck).**
   - Target: a pretrained small decoder fine-tuned for MT that closes the En→XX gap (about 20 vs 38 chrF++ at very-low-resource).
   - Baselines: NLLB-200 3.3B, MADLAD-400 3B and OMT-LLaMA 1B/3B.
   - Measured by: FLORES+, BOUQuET and MeDLEy with chrF++, xCOMET and MetricX.
3. **Grammatical competence in low-resource languages.**
   - Measured by: MultiBLiMP. Goldfish wins here, which shows capacity dilution.
4. **Cross-lingual topic/understanding in the long tail.**
   - Measured by: SIB-200 (205 languages) and Taxi1500 (1,500+ languages) under probing.
   - Weaker signal, but it covers the long tail cheaply.
5. **Tokenization equity.**
   - Measured by: fertility/Gini across 500+ languages, as an architecture-plus-tokenizer co-design objective.
   - Caution: this must be reported separately from the architecture effect.

Taken together, the niche is "one small open model that is not dominated per-language by Goldfish on BPB and not dominated by NLLB-3.3B on long-tail MT after equal fine-tuning." No source found makes or meets this claim.

### Gaps
- I did not verify whether any late-2026 release (after OMT and Tiny Aya) fills this niche. The searches surfaced none, but coverage of Jul-Oct 2026 releases was thin.

## Q5. Fair comparison protocol for "significantly outperforms"

### Takeaway
Claims should be made under:
- matched active params and FLOPs;
- identical data (same per-language sampling and token budget) and the same tokenizer, or else BPB;
- multiple seeds with confidence intervals;
- results stratified by resource tier.

Separately, compare against released external baselines with clearly labelled unequal budgets.

### Cited Findings
- FineTasks defines a good task as one where models beat random, improve monotonically, vary little across seeds, and rank consistently across similar-size models. This argues for reporting seed variance and choosing tasks with high SNR — [FineTasks blog](https://huggingfacefw-blogpost-fine-tasks.hf.space/)
- Fair LM comparison across models with different language-ID needs: score the conditional second half of each sentence — [arXiv 2408.10441](https://arxiv.org/html/2408.10441v2)
- Tokenizer and vocabulary size alone move small-model MT by +26% relative En→XX chrF++ (128K→256K at 1B). This confound must be held fixed — [arXiv 2603.16309](https://arxiv.org/html/2603.16309)
- Data-tier definitions (high >50M, mid >1M, low 40K-1M, extremely low 1K-40K, zero <1K parallel documents) give a standard way to stratify — [arXiv 2603.16309](https://arxiv.org/html/2603.16309)
- Evaluation coverage disparity: Tiny Aya's claims are vendor-reported and await independent evaluation — [futureethics.ai](https://futureethics.ai/tiny-aya/)

### Inferences
Proposed protocol:
- (a) Internal controlled comparison. Same FineWeb2-derived corpus and per-language sampling temperature, same tokenizer, same tokens (for example 69B → 200B), matched active params (about 1.1B) and total-param budget reported. At least 3 seeds for the smallest configs. Report per-language BPB with bootstrap CIs, and win counts over N languages using a paired test (for example Wilcoxon signed-rank across languages). Break results down by resource tier.
- (b) External positioning. Compare against Goldfish (BPB), NLLB-200 3.3B / OMT-LLaMA 1B (MT after equal fine-tuning data), and Gemma3-4B / Tiny Aya / Qwen3.5-4B (SIB-200, Belebele, FLORES generative chrF). Label the differences in training tokens (6T for Tiny Aya, 15T for Apertus).
- (c) "Significant" should mean a CI-separated gain larger than the seed spread. Given the prior study's within-0.5pp result, a reasonable bar is ≥ 2 to 3% relative BPB on the long tail, or ≥ 2 chrF++ on En→XX very-low-resource.

### Gaps
- I found no community-standard published protocol for seed counts or significance tests specific to massively multilingual pretraining comparisons. The protocol above is inferred.
