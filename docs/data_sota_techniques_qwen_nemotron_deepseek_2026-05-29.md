# SOTA Data Techniques From Qwen, Nemotron, And DeepSeek

Date: 2026-05-29

This note translates the latest public Qwen, NVIDIA Nemotron, and DeepSeek
technical reports and release pages into concrete data-preparation decisions for
this Megatron Bridge multilingual pretraining study.

The key conclusion is simple: data is not a passive input. The strongest recent
models use staged, quality-weighted, domain-explicit data systems. For this repo,
the right target is not "download every multilingual corpus"; it is a frozen,
auditable, high-quality multilingual corpus with explicit capability anchors for
general knowledge, math, code, STEM, long context, and later post-training.

## Latest Public Artifacts Checked

- Qwen: [Qwen3 blog/report](https://qwenlm.github.io/blog/qwen3/) and
  [Qwen3 technical report](https://arxiv.org/abs/2505.09388). Newer Qwen3.5 and
  Qwen3.6 releases exist, but the most useful public text-foundation data recipe
  details remain the Qwen3 pretraining description.
- DeepSeek: [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437),
  [DeepSeek-R1 report](https://arxiv.org/abs/2501.12948), and
  [DeepSeek-V3.2 technical report](https://arxiv.org/abs/2512.02556). DeepSeek
  API news lists newer releases, but V3/V3.2/R1 are the public reports with
  concrete data-pipeline information relevant here.
- Nemotron: [Nemotron 3 family page](https://research.nvidia.com/labs/nemotron/Nemotron-3/),
  [Nemotron 3 Nano technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf),
  [Nemotron 3 Super training recipe](https://docs.nvidia.com/nemotron/latest/nemotron/super3/pretrain.html),
  and the Hugging Face Nemotron dataset family.
- Public multilingual backbone: [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
  and [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ).

## What The Reports Say About Data

### Qwen

Qwen3 reports roughly 36T pretraining tokens across 119 languages and dialects.
The important data lesson is not only scale: the corpus was expanded beyond web
text with PDF-like documents, model-assisted extraction/cleanup, synthetic
math/code data, and a three-stage pretraining schedule:

1. broad general pretraining on over 30T tokens,
2. a higher-quality STEM, code, and reasoning-heavy stage,
3. high-quality long-context data for context extension.

For this repo, Qwen is a recipe target, not a source. The pretraining corpus is
not publicly released in a form we can use. We should mirror the staging idea
and the emphasis on synthetic math/code only after provenance and contamination
gates exist.

### DeepSeek

DeepSeek-V3 reports 14.8T high-quality, diverse pretraining tokens. Compared
with V2, it explicitly increases math and programming samples, expands
multilingual coverage beyond English and Chinese, refines processing to reduce
redundancy while preserving diversity, applies Fill-in-Middle at document level
for code-style training, and adjusts tokenizer training for multilingual
compression efficiency.

DeepSeek-R1 shows the post-training side: reasoning capability can be induced by
large-scale RL and then stabilized with cold-start examples, rejection sampling,
SFT data, and distillation. This is not directly a pretraining corpus strategy,
but it tells us that pretraining manifests should already reserve provenance for
later reasoning, verification, and distillation data.

DeepSeek-V3.2 is even more post-training/data-generation focused. It uses
continued long-context pretraining, specialist distillation, mixed RL, and
large-scale agentic task synthesis with real and synthetic tool environments.
The actionable lesson is to keep tool-use, search, code-execution, and agentic
data as separate post-training stages, not mixed silently into the base corpus.

### Nemotron

Nemotron is the most actionable source family because NVIDIA released large
parts of the data for which they have redistribution rights. Nemotron 3 Nano
reports 25T pretraining tokens over 15 categories, with a two-phase curriculum:
a broad/diverse phase followed by a higher-quality phase. The mixture separates
web quality tiers, synthetic web, math, Wikipedia, code, academic text,
multilingual data, and synthetic SFT-style categories.

Nemotron 3 Super documents the same broad pattern at larger scale: 25T tokens,
two-phase curriculum, long-context support, and released datasets covering an
estimated 8-10T tokens of the internal blend. It also explicitly says users must
supplement missing categories.

The actionable released data includes:

- `nvidia/Nemotron-CC-v2.1`: 2.5T new English web tokens, including organic,
  translated-to-English, and synthetic rephrased slices.
- `nvidia/Nemotron-CC-Code-v1`: 427.9B high-quality code/web tutorial tokens
  extracted from Common Crawl code pages with rendering, LLM cleaning, and
  quality scoring.
- `nvidia/Nemotron-Pretraining-Code-v2`: GitHub/source-code updates plus
  synthetic code QA, review, rewriting, and transpilation data.
- `nvidia/Nemotron-CC-Math-v1`: math/STEM extraction at large scale.
- `nvidia/Nemotron-Pretraining-Specialized-v1`: synthetic RQA, InfiniByte,
  rewritten Wikipedia, math textbooks, scientific coding, and STEM SFT-style
  slices.

For this repo, Nemotron data should be capability-anchor data, not the
multilingual backbone. Most of it is English/code/math/specialized and gated by
NVIDIA data terms, so it needs access and license gates before entering a
release.

## Main Data Techniques To Copy

1. Staged pretraining, not one monolithic blend:
   - Stage 1: broad capability-anchored multilingual foundation.
   - Stage 2: high-quality reasoning, STEM, math, and code.
   - Stage 3: long-context continuous pretraining with true long documents.
   - Stage 4: SFT/RL/distillation data as a separate post-training lane.

2. Capability anchors plus multilingual coverage:
   - FineWeb2/FineWeb2-HQ, HPLT, CulturaX, GlotCC, MADLAD, and DCAD-style
     corpora solve coverage.
   - Nemotron, FineWeb-Edu, Dolma/DCLM, The Stack v2, FineMath, and OpenWebMath
     protect general capability, code, math, and STEM.
   - These should be balanced explicitly; neither side can replace the other.

3. Source-local quality metadata:
   - Preserve every source's own quality labels instead of flattening them.
   - Normalize them into repo manifests with source, domain, language, snapshot,
     quality tier, license, and filtering status.

4. Language-adaptive multilingual filtering:
   - Do not apply one English-centric quality threshold to 500+ languages.
   - Track language-script IDs, script mismatch, low-confidence LID, mixed
     language documents, and manual audit samples.

5. Cross-source deduplication and decontamination:
   - Most candidate corpora are Common Crawl derivatives and overlap heavily.
   - Deduplicate within source, across sources, across languages/scripts where
     feasible, and against benchmark exclusion sets.

6. Synthetic data only from high-quality seeds:
   - Nemotron and Qwen both use synthetic transformations heavily, but not as
     random filler.
   - Every synthetic sample needs teacher model, prompt/method, seed source,
     license implications, and contamination status.

7. Code and math are first-class domains:
   - Track code, math, STEM, scientific text, and educational data separately
     from general web text.
   - Run code license/provenance checks and math benchmark contamination checks
     before release.

8. Long-context data must be real long-context data:
   - Use books, papers, manuals, long code files, long document QA, and
     retrieval-style tasks.
   - Avoid pretending that concatenated short noisy pages are long-context data.

9. Tokenizer and fertility audits:
   - DeepSeek explicitly changed tokenizer data/pretokenization for multilingual
     compression.
   - This repo should report tokens-per-character and tokens-per-word by
     language/script before promoting a corpus.

## How We Get The Data

### Use Directly After Access/License Gates

- Multilingual backbone:
  - `HuggingFaceFW/fineweb-2`
  - `epfml/FineWeb2-HQ`
  - Wikimedia dumps
  - HPLT, CulturaX, MADLAD-400, GlotCC, Glot500/Glot2000, DCAD-2000 as
    supplements or coverage probes

- English/general capability anchors:
  - `nvidia/Nemotron-CC-v2`
  - `nvidia/Nemotron-CC-v2.1`
  - `HuggingFaceFW/fineweb-edu`
  - `allenai/dolma`
  - `mlfoundations/dclm-baseline-1.0`

- Code:
  - `bigcode/the-stack-v2`
  - `nvidia/Nemotron-CC-Code-v1`
  - `nvidia/Nemotron-Pretraining-Code-v2`

- Math/STEM:
  - `nvidia/Nemotron-CC-Math-v1`
  - `HuggingFaceTB/finemath`
  - `open-web-math/open-web-math`
  - `nvidia/Nemotron-Pretraining-Specialized-v1`

- Post-training reference data:
  - Nemotron SFT and RL data collections, separately from base pretraining
  - DeepSeek-R1 style cold-start, rejection sampling, and distillation as a
    design reference, not as copied data

### Treat As Recipe References, Not Sources

- Qwen pretraining data: not publicly released as a reusable corpus.
- DeepSeek V3/V3.2 pretraining and post-training data: not publicly released as
  reusable corpora, aside from model weights/reports.
- Closed/proprietary synthetic data from hosted models: usable only if license,
  generated-data terms, and thesis reproducibility are acceptable.

## Dataset Releases To Build

Keep the release ladder in `docs/multilingual_corpus_strategy.md`, but make the
first serious 200-language releases explicitly comparative:

- `corpus_200_proxy_capability_anchor_v1`
  - strong English/general/code/math/STEM share plus controlled FineWeb2
    multilingual layer.
- `corpus_200_proxy_multilingual_heavy_v1`
  - FineWeb2-first blend with smaller capability anchors.
- `corpus_200_proxy_balanced_frontier_v1`
  - middle blend; likely default if the first two expose tradeoffs.
- `corpus_200_proxy_low_resource_boosted_v1`
  - adds GlotCC/MADLAD/Glot500/DCAD rescue sources for weak languages.
- `stage2_reasoning_code_math_v1`
  - Nemotron/FineMath/OpenWebMath/Stack-style higher-quality second stage.
- `stage3_long_context_v1`
  - true long documents and long-context QA/retrieval data.

All releases must freeze:

- source IDs and versions,
- license/access status,
- language-script IDs,
- per-source and per-language counts,
- source and domain weights,
- quality filters,
- dedup/decontamination status,
- tokenizer recipe and fertility audit,
- Megatron `bin/idx` manifest lineage.

## Immediate Repo Decisions

1. Expand `configs/data_sources/source_inventory.json` with concrete source IDs
   for the open/gated sources above. Mark Qwen and DeepSeek as recipe references.
2. Build source availability adapters in this order:
   - FineWeb2 existing availability,
   - Hugging Face dataset-card/manual availability for gated Nemotron sources,
   - The Stack v2 and math sources,
   - HPLT/CulturaX/MADLAD/GlotCC coverage probes.
3. Add corpus blend files for the three 200-language proxy families before
   downloading large data.
4. Add audit outputs for:
   - language/script confidence,
   - source/domain shares,
   - English dominance,
   - code/math/STEM shares,
   - dedup and contamination status,
   - tokenizer fertility by language.
5. Do not promote any corpus to training until the frozen release manifest and
   audit report exist.
