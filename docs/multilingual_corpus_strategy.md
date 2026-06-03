# Multilingual Corpus Strategy

## Purpose

This repo should treat data preparation as a first-class research system. The
goal is to build a high-quality multilingual pretraining corpus for 500+
languages, with 200-language tiers as the first practical scaling milestone.
The corpus must support Megatron Bridge pretraining experiments, architecture
comparisons, and later post-training work.

For source-level recommendations and candidate datasets, read
`docs/multilingual_data_source_inventory.md`.

For the concrete implementation sequence, read
`docs/dataset_construction_plan.md`.

For the Qwen, Nemotron, and DeepSeek data-technique synthesis behind the current
source priorities, read
`docs/data_sota_techniques_qwen_nemotron_deepseek_2026-05-29.md`.

For the current fixed 200-language HQ-first collection policy, read
`docs/l200_hq_data_collection_plan_2026-05-29.md`.

For non-English STEM, math, physics, and reasoning source candidates, read
`docs/non_english_stem_dataset_search_2026-06-01.md`.

For accepted HQ/STEM source availability integration into the L201 planning
blend, read `docs/hq_source_availability_integration_2026-06-01.md`.

For the Qwen-style 30T/5T two-stage schedule translated to L201 10B scale, read
`docs/qwen_style_data_schedule_2026-06-01.md`.

This is not the old LoRA-adapter extension setting. The pipeline now needs to
answer a harder question: which data mixtures and training stages produce strong
massively multilingual base models while preserving general intelligence,
reasoning, math, code, and instruction-following potential.

## Motivation From Current SOTA

Recent competitive models are trained with very large and carefully staged data
budgets:

- [Qwen3](https://arxiv.org/abs/2505.09388) reports 36T tokens across 119
  languages/dialects, with a three-stage pretraining setup: broad general
  pretraining, a higher-quality STEM/coding/reasoning stage, and a long-context
  stage.
- [DeepSeek-V3](https://arxiv.org/abs/2412.19437) reports 14.8T diverse,
  high-quality pretraining tokens, followed by SFT and RL.
- [Nemotron 3 Nano](https://docs.nvidia.com/nemotron/nightly/nemotron/nano3/README.html)
  reports 25T pretraining tokens, curriculum learning, SFT, and GRPO-based
  multi-environment RL.
- [FineWeb2](https://arxiv.org/abs/2506.20920) is the closest public reference
  for multilingual web-scale curation: over 1000 languages, almost 100 Common
  Crawl snapshots, language-adaptive filtering/deduplication, and dataset
  rebalancing.
- [OpenAI gpt-oss](https://openai.com/index/introducing-gpt-oss/) and
  [Nemotron-Cascade 2](https://research.nvidia.com/labs/nemotron/nemotron-cascade-2/)
  both reinforce that base pretraining is only one part of the final quality
  story; strong SFT, RL, and distillation plans must be anticipated early.

Local experiments will not match 14T-36T token budgets initially. The practical
path is quality first, then scale: every token included should be defensible by
language quality, domain value, deduplication, and contamination checks.

## Target Corpus Shape

The corpus should be versioned as staged dataset releases:

- `corpus_004_smoke`: four-language fixture for end-to-end validation.
- `corpus_012_dev`: small multilingual development tier for fast iteration.
- `corpus_072_mid`: medium tier for sampling, audit, and early scaling checks.
- `corpus_200_study`: first serious multilingual study tier.
- `corpus_500_plus`: target-scale corpus once the pipeline is proven.
- `corpus_1000_plus_probe`: optional full FineWeb2 coverage probe for
  availability, language ID quality, and low-resource-language diagnostics.

Each release needs immutable manifests:

- selected languages and scripts
- source datasets and snapshots
- filtering rules and versions
- dedup settings and cluster metadata
- per-language document and token counts
- train/validation/test split assignment policy
- contamination exclusions
- sampling weights and up/downsampling ratios
- tokenizer and Megatron `bin/idx` manifest paths

## Data Sources

Start from open and reproducible sources, but do not assume multilingual web
data alone is enough for a strong general model. The preferred strategy is a
capability-anchored blend: high-quality English/general, code, math, STEM, and
educational data preserve intelligence benchmark performance, while a large
controlled multilingual layer gives broad language coverage.

- Web: FineWeb2 as the initial backbone for broad multilingual coverage, not as
  the whole training mixture.
- Reference text: Wikipedia, Wikibooks, open textbooks, public-domain books,
  and educational corpora where licensing permits.
- Code: permissively licensed code and code-instruction corpora, tracked
  separately from natural-language web data.
- Math/STEM: proofs, textbooks, problem statements, solutions, and synthetic
  derivations with strict quality and contamination controls.
- Parallel and translated data: use carefully for low-resource support, but
  avoid letting translationese dominate natural language modeling.
- Synthetic data: include only when it increases density for specific
  capabilities, languages, or domains; keep teacher/model provenance in the
  manifest.

Do not blend all sources blindly. Every source should have a domain label,
license note, language coverage summary, quality score, and recommended stage.

## Quality Pipeline

The data pipeline should be built as explicit gates:

1. Source inventory
   - Record source, license, snapshot/date, size, language labels, and known
     risks.

2. Language identification and script validation
   - Use language-script IDs such as `eng_Latn`.
   - Track confidence, ambiguous documents, script mismatch, and likely mixed
     language documents.
   - Sample manual audits for high-impact and low-resource languages.

3. Document normalization
   - Normalize encoding, whitespace, boilerplate, paragraph structure, and
     metadata.
   - Preserve enough raw provenance to trace bad data back to source shards.

4. Quality filtering
   - Apply language-adaptive thresholds for document length, symbol ratios,
     repetition, boilerplate, line quality, URL density, and malformed Unicode.
   - Add classifier-based quality filters where available, but keep heuristic
     fallbacks for low-resource languages.

5. Deduplication
   - Run exact and near-deduplication before sampling.
   - Keep duplicate cluster sizes because they are useful for rehydration or
     quality-aware rebalancing.
   - Dedup within language, across languages/scripts, and against evaluation
     corpora where feasible.

6. Safety and toxicity filtering
   - Track toxic, adult, hateful, malware, and private-information indicators.
   - Avoid over-filtering low-resource languages with English-biased safety
     tools; report uncertain cases separately.

7. Contamination filtering
   - Maintain benchmark exclusion sets for multilingual evals, math, code, and
     instruction benchmarks.
   - Run n-gram or MinHash checks before releasing training shards.

8. Sampling and mixture construction
   - Use document-level sampling decisions.
   - Record per-language upsampling and downsampling ratios.
   - Prefer controlled smoothing over naive equal-token or raw-proportional
     mixtures.

9. Tokenization and audit
   - Convert selected shards into Megatron GPT `bin/idx` prefixes.
   - Emit `megatron_data_manifest.json`.
   - Verify per-language prefix files, document counts, token counts, and blend
     weights before training.

## Training Stages

Plan corpus releases around training stages instead of one monolithic dump:

### Stage 1: Capability-Anchored Multilingual Foundation

Purpose: preserve strong general benchmark capability while building broad
multilingual competence.

Mixture:

- high-quality English/general/educational data
- high-quality multilingual web
- reference and educational text across languages
- meaningful code/math/STEM share from the beginning
- broad 200-to-500+ language coverage

Policy:

- prioritize data quality, then language balance
- cap extreme upsampling
- cap math/STEM-only HQ sources so they enrich rather than replace general
  language modeling; the current L201 default uses Nemotron's disclosed Phase 1
  math + STEM-SFT share (`17.5%`) as the per-language ceiling
- keep English strong intentionally, but measure and cap accidental dominance
- compare at least one capability-anchored blend against one multilingual-heavy
  blend before committing to larger runs

### Stage 2: High-Quality Reasoning, STEM, And Code

Purpose: general intelligence, math, code, and structured reasoning.

Mixture:

- filtered STEM and textbook data
- permissive code
- math problems and explanations
- synthetic reasoning data with teacher provenance
- multilingual reasoning and translation-aware samples

Policy:

- keep this as a distinct higher-quality stage
- use a separate refinement release when mimicking frontier training; the
  current L201 Nemotron-style plan uses a `94%` foundation / `6%` quality split
  and raises the math/STEM per-language ceiling to `34.8%` only in Phase 2
- track domain shares separately from language shares
- avoid benchmark contamination aggressively

### Stage 3: Long Context

Purpose: extend context length and long-document coherence.

Mixture:

- long documents, books, papers, manuals, long code files
- multilingual long-form documents where available
- synthetic long-context retrieval and summarization examples only when useful

Policy:

- require long-document quality audits
- preserve document boundaries
- avoid padding the stage with low-quality long web pages

### Stage 4: Post-Training Preparation

Purpose: make the base model usable and competitive after pretraining.

This repo is focused on pretraining, but data planning should anticipate:

- multilingual SFT
- math/code/reasoning SFT
- tool and agent traces
- preference data
- RLVR environments and verifiable reward datasets
- distillation from stronger teacher models

Do not mix post-training data into pretraining by default. Track it as a
separate release family.

## Sampling Policy

The sampling plan should optimize for multilingual performance first while
preserving strong general capabilities.

Because the best mixture is unknown, maintain multiple dataset candidates and
compare them with small proxy models before scaling. At minimum, compare a
capability-anchored blend, a multilingual-heavy blend, and a balanced blend.
Additional stress tests should include low-resource-boosted and
domain-heavy-reasoning variants when compute allows.

Recommended default:

- select language tiers explicitly
- compute available document and token mass per language
- use alpha-smoothed language sampling for large runs
- cap extreme upsampling for very low-resource languages
- report the highest upsampled and downsampled languages
- keep document-level splits stable by language and seed

The manifest must make it possible to answer:

- how many documents and tokens each language contributed
- which languages were capped by availability
- which languages were upsampled
- how English was handled
- how much data came from web, code, math, STEM, books, and synthetic sources

## Evaluation Coupling

Corpus releases are not valid without matching evaluation plans.

At minimum, each serious tier should include:

- multilingual classification and understanding: SIB200, Belebele, INCLUDE,
  MMMLU or similar
- translation or cross-lingual transfer: FLORES-style tasks where appropriate
- math and STEM: GSM8K/MATH-style and multilingual variants
- code: HumanEval/MBPP/EvalPlus/MultiPL-E-style tasks
- general knowledge and reasoning: MMLU, MMLU-Pro, BBH, GPQA-style tasks
- contamination reports for every benchmark family used

For low-resource languages, include qualitative/manual spot checks; automatic
metrics alone are not enough.

## Implementation Priorities

1. Add a corpus manifest schema.
2. Add a source inventory format for FineWeb2 and any added source.
3. Add a per-language availability report for 200 and 500+ tiers.
4. Extend sampling reports with token counts, source/domain shares, and
   up/downsampling extremes.
5. Add contamination-list plumbing before any serious benchmark-driven claim.
6. Add tokenization audit outputs for Megatron prefixes beyond file existence.
7. Add release directories for dataset manifests and immutable plan outputs.
8. Add cluster profiles for sampling, tokenization, and audit before scaling
   training.
9. Build a small `corpus_012_dev` release and verify end-to-end.
10. Build `corpus_200_study`, then decide whether the 500+ tier is source- or
    compute-limited.

## Agent Rules

- Treat corpus construction as part of the experiment, not preprocessing
  plumbing.
- Do not change sampling or filtering without updating manifests and audits.
- Prefer checked-in JSON/CSV manifests over prose claims.
- Keep cluster paths in profiles, not Python.
- Preserve document-level sampling semantics unless there is an explicit,
  reviewed reason to change them.
- Report quality and balance failures directly; do not hide them by loosening
  thresholds.
