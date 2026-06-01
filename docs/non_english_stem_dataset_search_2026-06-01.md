# Organized Non-English STEM Dataset Search

Date: 2026-06-01

This is the implemented organized search pass for high-quality non-English
STEM, math, physics, science, code, and reasoning data for the fixed L200
corpus.

Artifacts:

- `reports/data_prep/non_english_stem_source_audit.tsv`
- `reports/data_prep/non_english_stem_source_audit.json`
- `reports/data_prep/l200_weak_tail_stem_search.tsv`
- `reports/data_prep/l200_weak_tail_stem_search.json`
- `reports/data_prep/chinese_l201_recommendation.tsv`
- `reports/data_prep/chinese_l201_recommendation.json`

## Bottom Line

We should not claim the search is exhaustive, but we now have a structured
candidate registry that is good enough to start source-access checks and
availability adapters.

Current counts from the audit:

- audit rows: `44`
- mapped L200 language IDs with at least one accepted/candidate STEM-related
  source: `25`
- accepted or near-accepted non-English L200 STEM post-training families:
  `3` (`nemotron_sft_multilingual_v1`,
  `nemotron_post_training_dataset_v2`, `swallow_nemotron_post_training_v1`)
- high-priority L200 post-training candidates now include Reason_XL,
  mCoT-MATH, Turkish Math 186k, Korean Orca Math DPO, Indonesian Math 50k,
  GSM8K Urdu, Arabic Math SFT, and DAGGER Bengali
- L200 candidate source families also include InfoBay textbook/QA previews,
  NalandaData Indic education, Kurdish Medical Corpus, and BanglaSTEM
- broad discovery candidates: FinePDFs, Common Corpus OpenScience, SciLaD,
  HPLT, Wikimedia
- high-value non-L200 Chinese candidates: AutoMathText-V2, UltraData-Math,
  Chinese Cosmopedia, OpenCSG Chinese FineWeb-Edu, BAAI CCI4.0-M2, SmallCorpus,
  GLM/Kimi reasoning cleaned datasets, and Chinese/English SFT/CoT sources

The current generated L200 source plan remains unchanged:

```text
languages = 200
exact_base_hq = 20
fallback_primary = 180
```

That is intentional. Newly found data is not promoted into the training policy
until access, license, full-size availability, script mapping, and contamination
checks pass.

## Chinese Recommendation

Add `cmn_Hani` as an explicit `L201` data-collection target. Do not swap out a
weak L200 language by default.

Reason:

- FineWeb2 has a very large Mandarin Chinese train row:
  `cmn_Hani`, `636,058,984` train documents, `543,543,038,750` words.
- Chinese has the strongest newly found non-English STEM/math source cluster:
  AutoMathText-V2, UltraData-Math, Chinese Cosmopedia, OpenCSG Chinese
  FineWeb-Edu, BAAI CCI4.0-M2 Base/CoT, CCI3-HQ, and SmallCorpus.

Decision:

- For data discovery and corpus construction, treat Chinese as
  `L200 core + cmn_Hani capability extension`.
- Keep all current 200 languages because weak languages such as `zsm_Arab`,
  `tuk_Arab`, and `rmy_Cyrl` are useful low-resource stress tests.
- Do not silently edit `configs/pg_language_groupings/200_languages_grouping.json`.
- If a strict 200-language training run is later required, handle Chinese as an
  explicit ablation or replacement decision, not as part of this search pass.

## Weak-Tail Search Result

The weakest 25 FineWeb2-fallback L200 languages were searched explicitly.

Most had no clear training-ready STEM corpus found. The useful exceptions are:

- `ron_Cyrl`: CoRoLa has Romanian science-domain material, but script mapping is
  wrong for current L200 because the source is Romanian Latin.
- `mal_Latn`, `tam_Latn`: NalandaData/InfoBay-like Indic education sources may
  exist, but current L200 uses Latin-script IDs while source material is likely
  native script.
- `acm_Arab`: Arabic STEM textbook data may help only after dialect/LID audit;
  map to `arb_Arab` first.
- `wol_Latn`: Kallaama/agriculture text exists, but it is not a general STEM
  textbook corpus.
- `kmr_Cyrl`: Kurdish Medical Corpus is promising for `ckb_Arab`, not
  `kmr_Cyrl`.

Everything else in the weak-tail table remains FineWeb2 fallback for now.

## Promotion Rules

A candidate can move into `configs/data_sources/l200_hq_source_policy.json` only
when all are true:

1. full data access is available, not only a preview/sample;
2. license allows thesis training use and generated artifacts;
3. language-script mapping matches L200 or a documented script-policy decision;
4. source has enough scale for its intended stage;
5. contamination risk is documented;
6. source/domain labels are preserved in the manifest;
7. source is deduplicated against FineWeb2, HPLT, FinePDFs, Common Corpus, and
   other Common Crawl/PDF derivatives where relevant.

## Next Implementation Step

Build source availability adapters in this order:

1. Common Corpus OpenScience language/domain counts.
2. FinePDFs language/domain/OCR-quality counts.
3. HPLT quality-bin and domain/register availability.
4. NVIDIA/Reason_XL/mCoT post-training language split and dedup checks.
5. InfoBay/NalandaData access/license checks.
6. Chinese `cmn_Hani` L201 capability-extension manifest prototype.
