# HQ Source Availability Integration

Date: 2026-06-01

This pass fixes the first L201 HQ/STEM planning gap: accepted HQ sources now
have concrete availability rows instead of only prose scale notes.

## Artifacts

- `data_prep/source_availability/hq_source_availability.json`
- `data_prep/source_availability/hq_source_availability.tsv`
- `reports/data_prep/l201_hq_stem_alpha03_10b_plan.json`
- `reports/data_prep/l201_hq_stem_alpha03_10b_plan.tsv`
- `reports/data_prep/l201_hq_stem_alpha03_10b_language_quotas.tsv`

## Availability Sources

The availability table combines two evidence types:

- reported token counts from dataset cards/source inventory for datasets such
  as ArabicWeb24, FineWeb-Edu, Nemotron CC, Nemotron CC Math, FineMath,
  OpenWebMath, and SwallowMath-v2;
- public Hugging Face repository file-size metadata for language-partitioned
  datasets such as FineWeb2-HQ, Occiglot FineWeb, and OpenCSG Chinese
  FineWeb-Edu.

File-size rows are conservative planning proxies. They must be replaced by
exact tokenizer counts after materialization. Reported-token rows are still
metadata counts, not proof that access, license, deduplication, and
contamination gates have passed.

## Current L201 Plan Result

After regeneration with the frontier-mixture guardrail, the 10B-token L201 plan
allocates:

- `4,593,791,584` estimated tokens from accepted HQ sources;
  - `87,500,000` estimated tokens from current math/STEM HQ sources;
  - `4,506,291,584` estimated tokens from HQ reference/general sources;
- `5,406,208,416` estimated tokens from FineWeb2 fallback;
- `0` unfilled estimated tokens;
- `0` HQ metadata-gap languages.

The plan caps current `hq_stem` sources at `17.5%` of any single language
quota. This prevents languages with only math/STEM HQ data from losing their
general-language distribution.

Positive HQ allocations now cover 21 language IDs:

```text
arb_Arab, ces_Latn, cmn_Hani, dan_Latn, deu_Latn, ell_Grek, eng_Latn,
fra_Latn, hun_Latn, ind_Latn, ita_Latn, jpn_Jpan, nld_Latn, pol_Latn,
por_Latn, rus_Cyrl, slk_Latn, spa_Latn, swe_Latn, tur_Latn, vie_Latn
```

The planner now blends across available HQ sources within a language before
falling back to FineWeb2, instead of greedily consuming the first HQ source and
leaving other accepted HQ sources unused.

## Frontier Mixture Guardrail

The current public frontier reports do not all disclose exact source-level HQ
quotas. The disclosed quotas still imply a clear policy:

- Qwen3 uses roughly `30T` general-foundation tokens, then about `5T`
  higher-quality reasoning/STEM/code tokens, then a long-context phase with
  hundreds of billions of tokens. That makes the reasoning refinement about
  `14.3%` of the first two pretraining stages.
- DeepSeek-V3 reports `14.8T` diverse, high-quality pretraining tokens and says
  it increased math/programming while expanding multilingual coverage, but does
  not publish exact domain percentages.
- Nemotron 3 Nano publishes the most actionable exact mixture: Phase 1 is
  `23.5T` of `25T` (`94%`) and Phase 2 is `1.5T` (`6%`). Its Figure 3 shows
  math plus STEM-SFT at `17.5%` in Phase 1 and `34.8%` in Phase 2.

Implemented implication for our L201 data:

- `configs/corpus_blends/l201_hq_stem_alpha03_10b.json` is now guarded with
  `max_hq_stem_share_per_language = 0.175`.
- `configs/corpus_blends/l201_nemotron_phase1_foundation_alpha03_9_4b.json`
  materializes the Nemotron-style `94%` foundation phase.
- `configs/corpus_blends/l201_nemotron_phase2_quality_alpha03_600m.json`
  materializes the Nemotron-style `6%` quality-refinement phase with
  `max_hq_stem_share_per_language = 0.348`.
- `configs/corpus_blends/l201_qwen_stage1_general_alpha03_8571m.json` and
  `configs/corpus_blends/l201_qwen_stage2_quality_alpha03_1429m.json`
  materialize a Qwen3-style `30T:5T` schedule at 10B scale: `8.571B` broad
  foundation tokens followed by `1.429B` quality-refinement tokens.

This keeps broad multilingual/general data as the base distribution and uses
math/STEM HQ data as a controlled capability boost rather than a replacement.

## Remaining Work

The plan is still not a physical 10B corpus. The next step is to add
materialization adapters/export manifests for the accepted HQ sources, then
replace byte/reported-token proxies with exact tokenizer counts from the target
tokenizer and run deduplication plus contamination checks.
