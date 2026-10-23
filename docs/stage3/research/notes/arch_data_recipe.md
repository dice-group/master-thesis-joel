# Data and Training-Recipe Techniques for Small Massively Multilingual (500+ languages) LMs with Strong MT (as of Oct 2026)

Note on provenance: items marked **[verified]** were read from primary sources or search snippets of them during this session (2026-10-23). Items marked **[prior knowledge]** come from well-known papers that were not re-opened this session. Their URLs are canonical, but the exact numbers should be checked before they go into the final report.

## Monolingual long-tail corpora (size, language count, license, quality; how many languages are tiny)

### Takeaway
There are now several open web corpora that each cover 1,000+ languages: FineWeb2 (1,868 language-script pairs), DCAD-2000 (2,000+), GlotCC (1,000+) and Apertus's mix (1,811 languages). The long tail is still extremely thin and noisy. Only about 200 of FineWeb2's language-script pairs have at least 10k documents, and 70% of pairs are majority Bible or Wikipedia text. A 500+ language recipe therefore relies on roughly 150–250 languages with real web data plus a very large tail that is mostly religious or encyclopedic text, contaminated by LID errors. Model-based quality filtering (JQL, FineWeb2-HQ style) helps for the top ~35 languages but does not fix tail scarcity.

### Cited Findings
- **FineWeb2** [verified]: about 20 TB and about 5B documents from roughly 100 Common Crawl snapshots, covering 1,868 language-script pairs. Of these, 1,226 have more than 100 documents, 474 have more than 1,000 and only 203 have at least 10,000. The license is ODC-By. — [FineWeb2 paper, arXiv 2506.20920](https://arxiv.org/html/2506.20920)
- FineWeb2 long-tail quality [verified]: 1,320 of 1,868 pairs (70%) have more than half their documents from Bible or Wikipedia domains. Many low-resource corpora have fewer than 20 documents. False positives from related high-resource languages sometimes exceed 90%, and about a third of roughly 1,900 languages show more than 10% contamination. — [arXiv 2506.20920](https://arxiv.org/html/2506.20920)
- FineWeb2 "rehydration" [verified]: MinHash cluster sizes are kept as metadata and duplicates are upsampled with weights from 1 to 10, based on how often filters removed documents at each cluster size. The authors report a "strong performance uplift" but give no number. FineWeb2 beat CC-100, mC4, CulturaX and HPLT on 11 of 14 evaluated languages. — [arXiv 2506.20920](https://arxiv.org/html/2506.20920)
- The FineWeb2 HF card mirror describes about 8 TB compressed and almost 3T words. — [Danish gov mirror of HF card](https://sprogressource.digst.govcloud.dk/dataset/fineweb-2); [HF card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/main/README.md)
- **HPLT 3.0** [verified]: 198 languages, about 50 TB compressed, released July 2025, built from about 7.2 PB of Internet Archive and Common Crawl crawls (2012–2024). Non-English content is about 11.5B documents, 40T characters, or about 13.5T Gemma-3 tokens. More than half of all data is English. The LREC 2026 paper reports about 30T sub-word tokens in total, close to half non-English. — [HF HPLT3.0 card commit](https://huggingface.co/datasets/HPLT/HPLT3.0/commit/40f4027c4c4f39ff16c7cd56aaff15721c80e005); [LREC 2026 paper](https://aclanthology.org/2026.lrec-1.110/); HPLT v2: [MT Summit 2025](https://aclanthology.org/2025.mtsummit-2.21)
- **MADLAD-400** [verified]: a manually audited CommonCrawl dataset with about 3T tokens across 419 languages, plus a 5T-token "noisy" version without the final filters. Language counts by continent are Asia 149, Africa 87, Europe 89, Americas 66 and Oceania 26. It uses all CC snapshots up to 1 Aug 2022, and the HF card lists the license as ODC-BY. — [NeurIPS 2023 paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d49042a5d49818711c401d34172f9900-Abstract.html); [HF card](https://huggingface.co/datasets/allenai/MADLAD-400/blob/01ad5c885296970ecf9828c14218b8fd75436774/README.md)
- **DCAD-2000** [verified title/scope]: covers 2,000+ languages and treats data cleaning as anomaly detection. Its sources include FineWeb-2, MaLA and new CC dumps. — [arXiv 2502.11546](https://arxiv.org/pdf/2502.11546)
- **MaLA corpus / EMMA-500** [verified]: the corpus covers 939 languages. The 546 languages with more than 100k tokens were used to continually pretrain Llama-2-7B into EMMA-500, and one source puts the corpus above 74B tokens. A follow-up uses bilingual translation data for 500+ languages. — [EMMA-500, arXiv 2409.17892](https://arxiv.org/html/2409.17892v2); [MaLA bilingual adaptation, arXiv 2506.00469](https://arxiv.org/pdf/2506.00469)
- **GlotCC** [prior knowledge]: a CommonCrawl-derived corpus covering 1,000+ languages (about 2 TB), built with the GlotLID language-ID model (Kargaran et al., NeurIPS 2024 D&B). — [arXiv 2410.23825](https://arxiv.org/abs/2410.23825)
- **CulturaX** [prior knowledge]: about 6.3T tokens in 167 languages, built from mC4 and OSCAR with cleaning and deduplication. — [arXiv 2309.09400](https://arxiv.org/abs/2309.09400)
- **Common Corpus** [prior knowledge]: about 2T tokens of permissively licensed or public-domain text, which matters for compliance-first recipes. — [arXiv 2506.01732](https://arxiv.org/abs/2506.01732)
- **JQL (Judging Quality across Languages)** [verified]: LLM-annotated quality labels are distilled into lightweight multilingual-embedding annotators, which reach Spearman >0.87 against the teacher LLMs. JQL filtering beats FineWeb2's heuristic filtering across 35 languages, with gains on MMLU, HellaSwag and ARC in 13 European languages. It also retains more data (Spanish keeps more than 9% more tokens than the FineWeb2 baseline) and transfers to unseen languages and scripts. Throughput is about 11k docs/min on an A100. — [arXiv 2505.22232](https://arxiv.org/pdf/2505.22232); [JQL project page](https://huggingface.co/spaces/JQL-AI/JQL/blob/main/index.html)
- Cross-lingual quality classifiers for multilingual selection (2026) — [arXiv 2604.20549](https://arxiv.org/pdf/2604.20549). FineWeb2-HQ appears in a separate paper by Messmer et al. (EPFL), which uses embedding-based classifiers on the top ~20 FineWeb2 languages [prior knowledge, not verified this session].
- **Apertus** [verified]: 15T tokens from 1,811 languages, about 40% non-English, with a 5-stage curriculum that raises quality and the share of code and math. The final stage coincides with LR cooldown and adds high-quality data. It retroactively respects robots.txt, filters PII, toxic and non-permissive content, and uses the Goldfish loss against memorization. Code and math sources include StarCoderData, StarCoder-Edu, Stack v2 Edu, FineMath and MegaMath. — [Apertus report, arXiv 2509.14233](https://www.alphaxiv.org/abs/2509.14233v1); [literature summary](https://www.themoonlight.io/en/review/apertus-democratizing-open-and-compliant-llms-for-global-language-environments). Some press reports say "over 1,000" languages — [Gigazine](https://gigazine.net/gsc_news/en/20250904-switzerland-apertus).

### Inferences
- The exact number of languages with fewer than 100M tokens could not be found as a single figure. Proxy: FineWeb2 has only 203 pairs with at least 10k documents. Assuming a typical web document is 500–1,500 tokens, 10k documents is about 5–15M tokens. That implies roughly 1,650+ of 1,868 pairs are below about 15M tokens, and probably about 1,700+ are below 100M. A 500-language model will therefore have perhaps 300+ languages under 100M tokens, and most of those will be Bible or Wikipedia text.
- A practical union is FineWeb2 (base, ODC-By), HPLT 3.0 (extra depth for about 200 languages), MADLAD-400 (audited), and GlotCC and DCAD-2000 for tail coverage. It needs cross-corpus deduplication, since all of these draw on CC. Tail languages should be re-identified with GlotLID or ConLID and checked against related-language confusion before upsampling.
- Language-specific quality filters (JQL-style) are worth applying to the head and torso languages. In the tail, the binding constraint is quantity, so filters should be lenient there.

### Gaps
- No authoritative per-language token histogram across FineWeb2 or HPLT 3.0 was retrieved, so the "number of languages below 100M tokens" is only an estimate.
- FineWeb2-HQ's exact methodology and gains were not verified this session.
- I found no source for "FineWeb2 v2" or later versions beyond the 2025 release. HF published FineTranslations (see below), but I did not find a newer FineWeb2.
- Licenses: FineWeb2 and MADLAD are ODC-By. HPLT and GlotCC licenses were not verified this session; HPLT has historically used CC0 plus CC terms of use, but this needs checking.

## Parallel data: sources, contamination, evidence that it helps in pretraining, formats

### Takeaway
Parallel data is the single strongest lever for MT in a small pretrained LM. Removing the ~2% of naturally bilingual web documents cuts BLEU by 56%, and adding back only the parallel portion (~0.3% of tokens) recovers 91%. Placement and format matter. Parallel data late in training (or a parallel-concatenated stage followed by a standard stage) gives large BLEU gains, while front-loading it alone can collapse translation. FineTranslations (HF, early 2026: about 1T+1T tokens, 500+ languages paired with English) is the new massive source for parallel pretraining.

### Cited Findings
- **Mixed-language documents** (arXiv 2601.00364) [verified]: 1.35B model, about 143B tokens, en-fr/de/es. Bilingual documents are about 2% of the corpus, and parallel documents are about 14% of those (about 0.3% of all tokens). Mean BLEU over six directions was 22.3 for the full web data, 9.8 with bilingual documents removed (-56%), 20.2 with parallel documents added back (91% recovery) and 12.4 with code-switched documents added back. XQuAD EM fell from 30.4 to 27.5. Other understanding tasks stayed within about 1–2%. — [arXiv 2601.00364](https://arxiv.org/html/2601.00364v1)
- **How to Use Parallel Data for Multilingual Pretraining** (arXiv 2610.28838, Oct 2026) [verified]: 1.3B models trained from scratch on about 200B tokens of TransWebEdu en-fr and en-sw. It compares "PPT" (a document concatenated with its translation in one 2,048-token window, with "English:"/"French:" prefixes and alternating order) against "SPT" (documents sampled independently). PPT alone does not help understanding, and SPT eventually leads PPT by 12.7 BLEU on en-fr. **PPT→SPT** (20B tokens of SPT continuation) gives en-fr BLEU 34.03 vs 19.25 for SPT (+77%) at 120B, and 35.77 vs 22.29 at 180B. For en-sw it gives BLEU 13.18 vs 9.07 (+45%), with understanding 50.11 vs 49.38. SPT→PPT gives en-sw BLEU of only 1.54. — [arXiv 2610.28838](https://arxiv.org/html/2610.28838)
- **Just Go Parallel** (ACL 2025, arXiv 2506.13044) [verified via snippet/summary]: tested on en/zh/id. Parallel data placed at the end of training gives the best MT, while front-loading it lets translation ability decay to BLEU of about 0 from about 20. Training on one direction does not transfer zero-shot to the reverse direction. — [arXiv 2506.13044](https://arxiv.org/pdf/2506.13044); [summary](https://en.papernotes.org/ACL2025/multilingual_mt/just_go_parallel_improving_the_multilingual_capabilities_of_large_language_model/)
- **GemmaX2-28** (arXiv 2502.02481) [verified]: proposes a "Parallel-First Monolingual-Second" mix for continual pretraining (9B, 28 languages). It also documents the earlier disagreement between Xu et al. 2024 ("parallel matters less") and Guo et al. 2024 ("it still matters"). — [arXiv 2502.02481](https://arxiv.org/html/2502.02481)
- **Seed-X 7B** [verified abstract; staged details unverified]: pretrained from scratch on 28 languages with monolingual and parallel data. A third-party description gives three stages: monolingual data with quality tiers (medium-tier documents rewritten by an LLM, low tier dropped), then gradually more under-represented-language and bilingual data, then a final parallel-only stage with language-tagged concatenations. — [arXiv 2507.13618](https://arxiv.org/html/2507.13618v1); [blog (unverified)](https://www.xugj520.cn/en/archives/seed-x-multilingual-translation-model.html)
- **EuroLLM-9B** [verified via summary]: parallel data from Europarl, ParaCrawl, CCMatrix and similar sources, filtered with Bifixer, Bicleaner and CometKiwi-22. Document-level parallel data (Europarl, ParaDocs) is added in later phases. The anneal decays LR to 0 over about 40B tokens with 32.5% English and 23% code and math. EuroLLM-22B (arXiv 2602.05879) uses multi-phase training with progressively higher-quality data, but its exact parallel share was not retrieved. — [EuroLLM-22B arXiv 2602.05879](https://arxiv.org/html/2602.05879v1); [EuroLLM-9B review](https://www.themoonlight.io/review/eurollm-9b-technical-report); [EuroLLM v1 arXiv 2409.16235](https://arxiv.org/html/2409.16235v1)
- Prior work cited in 2610.28838 [verified as citations]: Kondo et al. 2024 (CPT on parallel data improves MT), Qorib et al. 2025 (a short parallel stage after English-heavy pretraining gives strong MT), Lin et al. 2025 (parallel composition and ordering in decoder-only models) and Wu et al. 2025 (concatenating title-matched Wikipedia articles aids adaptation). — [arXiv 2610.28838](https://arxiv.org/html/2610.28838)
- **FineTranslations** (HF, Jan 2026) [verified secondary]: more than 1T tokens of parallel text between English and 500+ languages, made by translating FineWeb2 non-English documents into English with Gemma-3-27B (described as "1+1T tokens"). HF reports that models trained on the English side match original FineWeb (internal result). Authors are Penedo, Kydlíček, Kargaran and von Werra. — [InfoQ](https://infoq.com/news/2026/01/huggingface-fine-translations/); [HF FW README commit](https://huggingface.co/spaces/HuggingFaceFW/README/commit/c2367473feb7ba1cc8fcfeb74eec691882decbe8); dataset: huggingface.co/datasets/HuggingFaceFW/finetranslations. The license was not verified, but it is likely ODC-By plus Gemma terms on the outputs (check).
- **SMOL (Google 2025)** [verified]: professionally translated data. The v1 paper covers 115 under-represented languages with 6.1M translated tokens, split into SmolSent (sentences) and SmolDoc (documents, with factuality ratings). v2 covers 124+ languages, and the HF card now claims 221 low-resource languages. — [arXiv 2502.12301](https://arxiv.org/html/2502.12301v2); [HF mirror](https://huggingface.co/datasets/mabsoutwassim/smol). The license is reported as CC-BY-4.0 [prior knowledge, verify].
- **eBible corpus** [verified]: 1,009 Bible translations covering 833 languages in 75 families, with NLLB-based MT benchmarks. The 2026 Omnilingual MT paper (Meta, 1,600 languages) relies heavily on eBible-tool downloads. — [arXiv 2304.09919](https://arxiv.org/pdf/2304.09919); [Omnilingual MT, arXiv 2603.16309](https://arxiv.org/pdf/2603.16309). Licenses vary per translation (many CC-BY-NC/ND or public domain), so commercial-safe subsets must be filtered.
- **NLLB / OPUS / Tatoeba / MT560** [prior knowledge]: NLLB covers 200 languages with FLORES-200, NLLB-Seed and mined bitext (CC-BY-SA for FLORES; mined data via OPUS) — [arXiv 2207.04672](https://arxiv.org/abs/2207.04672). OPUS is the main aggregator (per-corpus licenses) — [opus.nlpl.eu](https://opus.nlpl.eu). Tatoeba Challenge has about 500 languages, CC-BY 2.0 FR — [Tiedemann 2020](https://aclanthology.org/2020.wmt-1.139/). MT560 has about 500 languages — [Gowda et al. 2021](https://aclanthology.org/2021.acl-demo.37/).

### Inferences
- For a small 500+ language model, a strong default is to keep naturally bilingual web documents (do not filter them out as "mixed-language"). Then add 1–5% parallel data, ramp it into the second half or annealing phase, format it as tagged concatenation in both directions (directionality does not transfer), and follow it with a short standard-format stage (PPT→SPT).
- FineTranslations is the only parallel resource at web scale (about 1T tokens) for 500+ languages. Its X→En direction from FineWeb2 documents gives authentic source-side text in the tail, which is better for X→En but also usable reversed (En→X with synthetic English source). Bible and SMOL add human-quality signal for the very long tail.
- Use document-level parallel data (SmolDoc, ParaDocs, FineTranslations documents) instead of only sentences, because PPT gains were measured at document level.

### Gaps
- No ablation for 500+ languages of parallel-data proportion or placement was found. All controlled studies use 2–28 languages.
- The exact parallel-data shares in PaLM, Tower+, EuroLLM-22B and Apertus were not retrieved this session.
- There is no FLORES "train" split. FLORES-200 has only dev and devtest, and NLLB-Seed is the train-like companion, so "Flores-train contamination" mostly means overlap of FLORES source sentences with Wikinews, Wikivoyage and Wikibooks pages crawled into the web corpora [prior knowledge on FLORES provenance].

## Synthetic data: back-translation, translated English HQ data, rephrasing; effect on low-resource; translationese

### Takeaway
Machine-translating high-quality English corpora works remarkably well at 1B scale. TransWebLLM (1.3B, trained on 1.7T tokens of FineWeb-Edu translated into 9 languages) matches or beats Llama-3.2, Qwen2.5 and Gemma-3 of similar size, despite about 10x less data. LLM rephrasing (REWIRE, Nemotron-CC) gives about 1–5 point gains in English. Translationese is a documented risk, so translated data should supplement authentic text rather than replace it, especially for generation quality in tail languages.

### Cited Findings
- **TransWebEdu / TransWebLLM** (EMNLP 2025) [verified]: FineWeb-Edu translated into 9 languages gives 1.7T tokens. A 1.3B model trained from scratch matches or outperforms Llama-3.2, Qwen2.5 and Gemma-3 at similar size with an order of magnitude less data. Adding fewer than 5% domain-specific tokens in continued pretraining yields SOTA in Arabic, Indonesian, Swahili and Welsh on understanding and commonsense. The earlier version (CuatroLLM) used 300B tokens in fr/de/es. Released under OSI licenses. — [EMNLP 2025](https://preview.aclanthology.org/setup/2025.emnlp-main.1426); [arXiv 2410.23956](https://arxiv.org/abs/2410.23956v2); [arXiv 2502.13252](https://arxiv.org/html/2502.13252)
- Helsinki-NLP has released a FineWeb-Edu-translated dataset — [HF card](https://huggingface.co/datasets/Helsinki-NLP/fineweb-edu-translated/blob/d9ef21ad9b51da215d32277eca0a93550753be61/README.md) (scale and languages not verified).
- Translationese risk: "Dialects of Translationese Shape Language Model Learning" (2026) studies how different translation sources shape LM learning — [arXiv 2602.16469](https://arxiv.org/pdf/2602.16469) (only the title and the FineTranslations citation were verified).
- **Nemotron-CC** [prior knowledge]: a 6.3T-token English CC corpus (about 4.4T real + 1.9T synthetic rephrasings) built with classifier ensembles and LLM rephrasing. An 8B model on 1T tokens gained about +5.6 MMLU over DCLM. — [arXiv 2412.02595](https://arxiv.org/abs/2412.02595)
- **REWIRE** (Meta, 2025) [prior knowledge]: rewrites low-quality documents that filters would discard. Mixing them with high-quality raw text gave about +1.0/+1.3/+2.5 pp on 22 tasks at 1B, 3B and 7B. — [arXiv 2506.04689](https://arxiv.org/abs/2506.04689)
- Seed-X rewrote medium-quality monolingual and bilingual data with an LLM [unverified secondary] — [blog](https://www.xugj520.cn/en/archives/seed-x-multilingual-translation-model.html)
- Back-translation [prior knowledge]: the classic NMT augmentation (Sennrich et al. 2016) is used in NLLB for low-resource directions — [arXiv 1511.06709](https://arxiv.org/abs/1511.06709); [NLLB](https://arxiv.org/abs/2207.04672)

### Inferences
- For 500+ languages, full-corpus translation into every tail language is not feasible, and MT quality for tail languages (chrF often below 30) would inject noisy translationese. A better split is to translate English HQ/edu data into the top ~30–60 languages where MT is good, and use FineTranslations-style X→En translation for the tail. That keeps the tail-language side authentic.
- Rephrasing tail-language text with a multilingual LLM risks drifting into a related high-resource language. Use it only where the rewriter's LID-verified output quality is checked.

### Gaps
- I found no published "Nemotron multilingual synthetic" pretraining corpus details this session.
- No quantified study of synthetic-data gains specifically for languages with <100M tokens was found.

## Sampling and curriculum (temperature/UniMax, repetition limits, annealing, ordering; Apertus/EuroLLM/Gemma)

### Takeaway
The current consensus is UniMax-style sampling (roughly uniform across languages, capped at a few epochs per language). This rests on Muennighoff's finding that up to ~4 epochs of repetition costs almost nothing, while beyond ~16 epochs repetition has negligible value. It is combined with multi-stage curricula that end in an LR cooldown on the highest-quality data, plus more code, math and parallel data (Apertus 5 stages; EuroLLM multi-phase; Seed-X with parallel last).

### Cited Findings
- **UniMax** [prior knowledge]: allocates budget uniformly across languages but caps any language at N epochs. It beats temperature sampling, and the gap widens with scale (used for umT5 and Gemma 3). — [Chung et al., arXiv 2304.09151](https://arxiv.org/abs/2304.09151)
- **Data-constrained scaling** [prior knowledge]: up to about 4 epochs of repeated data is about as good as unique data, and the value of repetition decays to about zero beyond about 16 epochs. — [Muennighoff et al., arXiv 2305.16264](https://arxiv.org/abs/2305.16264)
- FineWeb2 rehydration upsamples by duplicate-cluster size (weights 1–10), as an alternative to blind epoching [verified] — [arXiv 2506.20920](https://arxiv.org/html/2506.20920)
- **Apertus** 5-stage curriculum, rising quality and code/math share, with the last stage at LR cooldown [verified secondary] — [summary](https://www.themoonlight.io/en/review/apertus-democratizing-open-and-compliant-llms-for-global-language-environments); [arXiv 2509.14233](https://www.alphaxiv.org/abs/2509.14233v1)
- **EuroLLM-9B** anneals over about 40B tokens to LR 0 with 32.5% English and 23% code/math, adding document-level parallel data late [verified secondary]. EuroLLM-22B moves through phases of progressively higher-quality data — [arXiv 2602.05879](https://arxiv.org/html/2602.05879v1); [review](https://www.themoonlight.io/review/eurollm-9b-technical-report)
- Ordering of parallel data: put it late, or use PPT then SPT (see the section above) [verified] — [arXiv 2506.13044](https://arxiv.org/pdf/2506.13044); [arXiv 2610.28838](https://arxiv.org/html/2610.28838)
- **Gemma 3** [prior knowledge]: covers 140 languages, with more multilingual data in the mixture and a UniMax-inspired strategy against language imbalance, using a 262k SentencePiece vocabulary. — [arXiv 2503.19786](https://arxiv.org/abs/2503.19786)
- Seed-X raises the share of under-represented languages gradually across stages [unverified secondary] — [blog](https://www.xugj520.cn/en/archives/seed-x-multilingual-translation-model.html)

### Inferences
- Recipe sketch: (1) stable phase with UniMax across about 500 languages, a cap of about 4 epochs (at most ~8–16 for the tail with rehydration-style weighting), and naturally bilingual documents kept. (2) Mid stage adding parallel data (FineTranslations, OPUS-filtered) in PPT format. (3) Cooldown with HQ-filtered head-language data (JQL), translated edu data, code and math, SMOL/Bible/NLLB-Seed for the tail, and a final short SPT block. This combines the three verified effects: parallel late, PPT→SPT, and quality annealing.
- Ordering by resource level (high-resource first, then tail) is supported only by unverified Seed-X descriptions and the general annealing literature. Treat it as a hypothesis to ablate.

### Gaps
- I found no published Apertus per-stage language-mix table or tail epoch cap this session.
- I found no controlled study of the UniMax epoch cap for 500+ languages at <1B scale.

## Capability anchor data (code/math) and multilingual reasoning at small scale

### Takeaway
All modern multilingual reports raise code and math late in training (Apertus progressively, EuroLLM to 23% in the anneal). No controlled evidence specific to small massively multilingual models was retrieved, so the share should be treated as a tunable.

### Cited Findings
- Apertus raises the share of math and code across 5 stages, using StarCoderData, StarCoder-Edu, Stack v2 Edu, FineMath and MegaMath [verified secondary] — [summary](https://www.themoonlight.io/en/review/apertus-democratizing-open-and-compliant-llms-for-global-language-environments)
- EuroLLM-9B's anneal uses 23% code and math [verified secondary] — [review](https://www.themoonlight.io/review/eurollm-9b-technical-report)

### Inferences
- At small scale, code and math compete with the tail-language budget. A reasonable starting point is about 5–10% in the stable phase and 15–25% in the anneal, with multilingual math (translated GSM-style data) tested as a cross-lingual reasoning bridge.

### Gaps
- I found no source quantifying the effect of code and math on multilingual reasoning or MT for models under 2B parameters in 500+ language settings.

## Contamination and decontamination for FLORES/Belebele

### Takeaway
FLORES contamination is real and subtle. Bloomz (trained on FLORES) shows cross-directional contamination, where target-side memorization inflates unseen directions, and source-side paraphrasing does not remove it. Belebele is built on FLORES passages, so FLORES decontamination also protects Belebele. Decontamination must cover all 200+ language sides, not just English.

### Cited Findings
- "When Flores Bloomz Wrong" (EACL 2026) [verified]: MT contamination is cross-directional, inflating unseen directions through target-side memorization. Memorization persists under source paraphrasing. Replacing named entities causes consistent BLEU drops in contaminated models, which works as a probe. — [arXiv 2601.20858](https://arxiv.org/pdf/2601.20858); [ACL Anthology](https://preview.aclanthology.org/credits/2026.eacl-short.26)
- Informal report of likely FLORES exposure in Claude 3 Opus, citing arXiv 2404.13813 (low reliability) — [HF CONDA contamination database](https://www.huggingface.co/spaces/CONDA-Workshop/Data-Contamination-Database/discussions/29)
- Belebele is derived from FLORES-200 passages (122 language variants) [prior knowledge] — [arXiv 2308.16884](https://arxiv.org/abs/2308.16884)

### Inferences
- Decontaminate with n-gram (for example 13-gram) or MinHash matching against FLORES-200/FLORES+ dev and devtest, Belebele and SMOL test splits on both the source and target sides of every language. Also drop crawled Wikinews, Wikivoyage and Wikibooks pages that match FLORES source URLs. Parallel sets such as NLLB-Seed, OPUS and FineTranslations should be checked too, because FLORES sentences can leak in through mined bitext.
- Keep a manifest of decontaminated document IDs per language, in line with the repo's auditable-manifest policy, and add the named-entity-replacement probe as a post-training check.

### Gaps
- I found no published study of Belebele-specific contamination.
- I did not verify whether FineWeb2 or HPLT 3.0 ran FLORES or Belebele decontamination.
