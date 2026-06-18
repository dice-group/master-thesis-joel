# Multilingual Data Source Inventory

## Purpose

This document tracks candidate data sources for the massively multilingual MoE
pretraining corpus. The target is a high-quality 500+ language dataset, with a
200-language study tier first. Multilinguality is the primary goal, but the
final base model also needs strong general reasoning, math, code, STEM, and
long-context capability.

Use this inventory before adding a new source to sampling profiles or corpus
manifests. Every source must be treated as a candidate until licensing,
availability, language labels, quality, deduplication, and contamination risks
are checked in the live environment.

For the concrete implementation sequence, read
`docs/dataset_construction_plan.md`.

For the SOTA data-technique synthesis from Qwen, NVIDIA Nemotron, and DeepSeek,
read `docs/data_sota_techniques_qwen_nemotron_deepseek_2026-05-29.md`.

For the fixed 200-language HQ-first collection policy and generated source
priority report, read `docs/l200_hq_data_collection_plan_2026-05-29.md`.

## Recommendation

Use a capability-anchored blend: start from the best available high-quality
English and domain data that produces strong general models, then add a large
controlled multilingual layer around it. FineWeb2 is the main multilingual
coverage backbone, not the whole training recipe.

1. Capability anchor: high-quality English/general, math, code, STEM, and
   synthetic-specialized data, especially Nemotron-style released data, The
   Stack v2, Nemotron-CC-Math, FineMath, OpenWebMath, FineWeb-Edu, Dolma, and
   DCLM-style filtered English.
2. Multilingual coverage backbone: FineWeb2.
3. Coverage rescue for 500+ languages: GlotCC, Glot2000/Glot500, DCAD-2000,
   and MADLAD-400 as candidate pools, not blindly mixed defaults.
4. Quality and coverage cross-checks: CulturaX, HPLT, OSCAR, mC4, CC100.
5. Recipe-only references: Qwen3 and unreleased internal model corpora.

The corpus should avoid stacking many Common Crawl derivatives without
cross-source deduplication. Most candidate sources overlap heavily.

The risk of a FineWeb2-heavy blend is that it may produce broad multilingual
coverage while underweighting the data types that drive intelligence
benchmarks: code, math, STEM, educational text, long-form reasoning, and
carefully curated synthetic data. The risk of an English capability-heavy blend
is that the model stays strong on English benchmarks but fails the central
multilingual goal. The study should explicitly search for the balance point.

## Candidate Sources

| Source | Coverage | Main role | Use decision |
| --- | ---: | --- | --- |
| [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | 1000+ languages | Main multilingual coverage backbone | Use first for multilingual layer |
| [GlotCC](https://arxiv.org/abs/2410.23825) | 1000+ languages | Minority-language coverage and LID pipeline reference | Evaluate for coverage gaps |
| [Glot2000/Glot500](https://github.com/cisnlp/Glot500) | 2000+/500+ languages | Low-resource coverage discovery | Evaluate, license/access check required |
| [DCAD-2000](https://arxiv.org/abs/2502.11546) | 2282 languages | 2000+ language coverage and anomaly-detection cleaning | Research candidate |
| [MADLAD-400](https://arxiv.org/abs/2309.04662) | 419 languages | Audited multilingual Common Crawl pool | Supplemental/cross-check |
| [CulturaX](https://arxiv.org/abs/2309.09400) | 167 languages | Large cleaned multilingual baseline | Supplemental/cross-check |
| [HPLT](https://arxiv.org/abs/2403.14009) | 75+ languages, larger newer releases | High-quality medium-resource web and metadata | Supplemental for covered languages |
| [OSCAR](https://oscar-project.org/) | broad multilingual web | Legacy/open web corpus and fallback availability | Reference/supplemental |
| [mC4](https://aclanthology.org/2021.naacl-main.41/) / CC100 | 100-ish languages | Legacy baseline corpora | Reference only unless needed |
| [Nemotron released data](https://research.nvidia.com/labs/nemotron/Nemotron-3/) | mostly English/code/math/specialized | Capability booster and recipe reference | Use with license gates |
| [Nemotron-CC-v2/v2.1](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1) | English-heavy | High-quality English web, synthetic rephrasing, translated-to-English | Use carefully, not multilingual backbone |
| [Nemotron-CC-Code](https://research.nvidia.com/labs/nemotron/Nemotron-3/) | code | Code pretraining booster | Candidate with license/provenance checks |
| [Nemotron-CC-Math](https://arxiv.org/abs/2508.15096) | math/STEM | Math and scientific content booster | High-priority capability source |
| [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2) | 600+ programming languages | Code pretraining | High-priority code source with license filtering |
| [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | math | Educational math pretraining | Use as open math booster |
| [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math) | math | Smaller high-quality math baseline | Use for ablation/cross-check |
| [FineWeb-Edu](https://arxiv.org/abs/2406.17557) | English educational web | General-quality English educational booster | Use carefully to avoid English dominance |
| [Dolma](https://arxiv.org/abs/2402.00159) | English | Transparent open English mixture | Use as reference or small capability layer |
| [DCLM](https://arxiv.org/abs/2406.11794) | English web pool | Data filtering/eval methodology, English quality source | Reference/capability layer |
| [Qwen3](https://arxiv.org/abs/2505.09388) | 119 languages in report | Data mixture and staging reference | Not directly usable unless data is released |

## Source Notes

### FineWeb2

FineWeb2 should remain the first multilingual coverage backbone because it is
recent, public, reproducible, and explicitly built for high-quality multilingual
pretraining. It covers over 1000 languages, uses almost 100 Common Crawl
snapshots, and documents language-adaptive filtering, deduplication, and
rebalancing.

Action:

- Build availability reports for 200, 500+, and optional 1000+ tiers.
- Keep source metadata such as snapshot, subset, language-script ID, document
  count, token count, and dedup cluster size where available.
- Use FineWeb2 as the default multilingual source unless a language is weak.
- Do not rely on FineWeb2 alone for math, code, STEM, or intelligence benchmark
  capability.

### GlotCC, Glot2000, And Glot500

GlotCC and Glot2000/Glot500 are important for language coverage. GlotCC reports
a clean document-level 2TB Common Crawl corpus over 1000 languages. Glot2000-c
is described as covering more than 2000 languages, with Glot500-c as the 500+
language subset above a sentence-count threshold.

Action:

- Use these as coverage probes for languages missing or weak in FineWeb2.
- Compare GlotLID language IDs against FineWeb2 language-script IDs.
- Do not mix by default until redistribution rights and quality are verified.
- Use samples for manual low-resource-language audits.

### DCAD-2000

DCAD-2000 is a newer research candidate with 2282 languages and anomaly
detection as the cleaning framing. It may be useful for the 500+ target and
for diagnosing what FineWeb2 misses.

Action:

- Treat as research candidate until data access, license, and quality are
  verified.
- Compare per-language availability and contamination risk before mixing.

### CulturaX

CulturaX is large and cleaned, but it covers 167 languages, so it cannot be the
500+ backbone. Its value is as a quality cross-check and supplement for
high/medium-resource languages.

Action:

- Use to compare token quality and language balance against FineWeb2.
- Deduplicate against FineWeb2 before any blend.
- Do not let it define the language tier.

### MADLAD-400

MADLAD-400 is useful because it is document-level, audited, and spans 419
languages. It is especially relevant for manual language-quality lessons and
low-resource caution cases.

Action:

- Evaluate for the 200 and 500+ tiers as a supplemental source.
- Use its language audit notes to flag risky languages.
- Deduplicate aggressively against FineWeb2 and other Common Crawl derivatives.

### HPLT

HPLT is strong for medium-resource languages and includes rich metadata in newer
releases, but language coverage is smaller than the 500+ target. It can improve
quality for languages it covers.

Action:

- Use as a high-quality supplement where language overlap exists.
- Preserve provenance and quality metadata.
- Avoid treating HPLT as the main multilingual coverage source.

### OSCAR, mC4, And CC100

These are useful references and fallback sources, but they are older and often
less competitive than FineWeb2-style pipelines. They are also likely to overlap
with newer Common Crawl derivatives.

Action:

- Use as baseline comparisons, not default training blend components.
- Include only when they add unique language coverage or useful ablation value.

### NVIDIA Nemotron Data

NVIDIA has released several high-value datasets and recipes for Nemotron 3.
The Super pretraining recipe documents a 25T-token horizon and says released
datasets cover an estimated 8-10T tokens, with missing categories users should
supplement. The Nemotron 3 family page lists data including Nemotron-CC-v2.1,
Nemotron-CC-Code, Nemotron-Pretraining-Code, specialized synthetic data, SFT
data, and RL data.

Action:

- Treat these as capability boosters and recipe references.
- Check Hugging Face access gates and data agreement constraints before use.
- Keep English-heavy Nemotron-CC separate from multilingual language-balance
  accounting.
- Use code/math/specialized datasets in Stage 2, not the general multilingual
  foundation stage, unless explicitly experimenting with blend effects.

### Qwen3 Data

Qwen3 is a crucial recipe target but not currently an open pretraining corpus.
The technical report describes 36T tokens, 119 languages/dialects, synthetic
math/code data, three-stage pretraining, and strong-to-weak distillation for
smaller models.

Action:

- Use Qwen3 as a target mixture/staging design, not as a direct source.
- Mirror the three-stage structure: broad multilingual foundation,
  high-quality STEM/code/reasoning, then long context.
- Consider teacher-generated synthetic data inspired by Qwen3 only after
  provenance, license, safety, and contamination controls are implemented.

### Code Sources

The Stack v2 should be the default code source candidate because it has broad
language coverage, provenance, and license metadata. Nemotron-CC-Code and
Nemotron-Pretraining-Code should be evaluated as high-quality boosters with
access/license checks.

Action:

- Filter by permissive license and preserve repository provenance.
- Deduplicate by file and repository.
- Keep code share explicit in manifests.
- Evaluate on HumanEval/MBPP/EvalPlus/MultiPL-E-style tasks.

### Math And STEM Sources

Nemotron-CC-Math is a high-priority source because it targets scientific and
math extraction at scale and reports improvements on MATH, MBPP+, MMLU, and
MMLU-STEM. FineMath and OpenWebMath are useful open baselines and ablation
sources.

Action:

- Keep math/STEM as a separate domain label.
- Use in Stage 2 high-quality reasoning/STEM/code pretraining.
- Run contamination checks against math benchmarks before use.
- Preserve equations and code blocks through tokenization.

### English Quality Sources

FineWeb-Edu, Dolma, and DCLM are English-heavy quality references. They can
improve general capability, but they can also drown out multilingual signal.

Action:

- Use capped shares only.
- Track English explicitly as its own language and domain.
- Prefer them for Stage 2 quality boosts or controlled ablations.

## Dataset Experiment Matrix

We do not know the best mixture in advance. Treat dataset construction as a
first-class experimental axis and train small proxy models before committing to
large runs.

Start with at least three dataset families for `corpus_200_study_proxy`, each
using the same tokenizer, architecture, training budget, and evaluation suite
where possible:

### Capability-Anchored Multilingual Blend

This is the preferred first serious recipe if the goal is to preserve strong
English/general benchmark performance while gaining multilingual capability:

- 35-50% high-quality English/general/educational data, including FineWeb-Edu,
  Dolma/DCLM-style filtered data, Nemotron-CC where license permits, and curated
  reference text.
- 25-40% multilingual natural-language data, primarily FineWeb2, with
  GlotCC/MADLAD/Glot500/DCAD gap filling after quality checks.
- 10-15% code from The Stack v2 and/or Nemotron code sources.
- 8-15% math/STEM from Nemotron-CC-Math, FineMath, OpenWebMath, and similar
  high-quality sources.
- 0-5% synthetic/specialized data, only with provenance and contamination
  controls.

### Multilingual-Heavy Blend

This is the ablation recipe for maximizing language coverage and measuring how
much capability is lost when multilingual web dominates:

- 60-75% multilingual natural-language data, primarily FineWeb2.
- 10-15% high-quality English/general/educational data.
- 5-10% code.
- 5-10% math/STEM.
- 0-5% synthetic/specialized data.

### Balanced Frontier Blend

This is the compromise recipe:

- 30-40% high-quality English/general/educational data.
- 35-45% multilingual natural-language data.
- 10-15% code.
- 8-12% math/STEM.
- 0-5% synthetic/specialized data.

### Low-Resource-Boosted Blend

This is the stress test for 500+ language equity:

- Start from the balanced frontier blend.
- Increase weights for low-resource languages with validated quality.
- Add GlotCC, Glot500/Glot2000, MADLAD-400, or DCAD-2000 only for languages
  where FineWeb2 is weak.
- Cap extreme upsampling and require manual sample audits for boosted languages.

### Domain-Heavy Reasoning Blend

This is the stress test for benchmark intelligence:

- Start from the capability-anchored blend.
- Increase math/STEM/code to the top of the allowed range or beyond in a
  controlled ablation.
- Keep multilingual natural language large enough to avoid producing an
  English-only coding/math specialist.

## Proxy-Scale Promotion Gates

Train proxy models before scaling a blend. Suggested ladder:

1. `smoke`: 4-12 languages, tiny model, proves data plumbing.
2. `proxy_200`: 200 languages, small model, short token budget, tests mixture
   direction.
3. `proxy_500`: 500+ languages, small model, same architecture and token budget
   where possible.
4. `scale_candidate`: larger model and longer run only for mixtures that pass
   proxy gates.

Promotion criteria:

- multilingual evals improve or remain competitive: SIB200, Belebele, INCLUDE,
  FLORES-style tasks, MMMLU where available
- general capability does not collapse: MMLU/MMLU-Pro, BBH, GPQA-style tasks
- math/code are competitive for model scale: GSM8K/MATH/EvalPlus/MultiPL-E
- per-language token balance and upsampling extremes are explainable
- no obvious contamination, PII, or safety-filter failure
- tokenization and Megatron manifests pass audit

Keep the exact same evaluation and reporting surface across blends so the
mixture decision is evidence-based, not preference-based.

For `corpus_500_plus`, keep FineWeb2 as the primary source, then use GlotCC,
Glot2000/Glot500, MADLAD-400, and DCAD-2000 to fill coverage gaps. Do not
upsample extremely low-resource languages without manual quality checks.

For Stage 2, increase math/code/STEM shares and reduce broad web share, similar
in spirit to Qwen3's reasoning stage and Nemotron's higher-quality phase.

For Stage 3, build a separate long-context release from long documents only.
Do not simply concatenate short web documents to fake long context.

## Required Checks Before Mixing

Every source must pass:

- license and use-rights review
- source-level manifest entry
- language/script ID mapping to the repo's canonical IDs
- per-language document and token availability report
- source-local quality sample
- cross-source dedup plan
- benchmark contamination check plan
- PII/safety filter plan
- stage assignment: general, reasoning/STEM/code, long-context, or post-training

## Immediate Next Tasks

1. Add `configs/data_sources/source_inventory.json` with the sources above.
2. Add a script to generate per-source/per-language availability reports.
3. Build a FineWeb2-only `corpus_200_study` candidate manifest.
4. Compare FineWeb2 coverage against GlotCC, Glot500/Glot2000, MADLAD-400,
   CulturaX, and HPLT.
5. Add a domain-source manifest for code/math/STEM boosters.
6. Define at least three `corpus_200_study_proxy` blends from the matrix above.
7. Run tiny end-to-end sample/tokenize/audit smokes for each blend before any
   training run.
8. Train small proxy models and promote only mixtures that pass the gates.
