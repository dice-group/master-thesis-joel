# Non-English STEM And Reasoning Dataset Search

Date: 2026-05-30

Question: do we have non-English high-quality STEM, math, physics, or reasoning
data beyond `nvidia/Nemotron-SFT-Multilingual-v1`?

Short answer: yes, there are candidates, but the accepted count remains small
until access, license, source quality, and contamination gates pass.

## Counts

For the current L200 language set:

- Accepted exact base-pretraining STEM/math/reasoning sources:
  - `1` language: `eng_Latn`.
- Accepted exact non-English post-training STEM/math/code source already in the
  L200 plan:
  - `5` languages: `deu_Latn`, `spa_Latn`, `fra_Latn`, `ita_Latn`, `jpn_Jpan`
    from `nvidia/Nemotron-SFT-Multilingual-v1`.
- Newly found non-English STEM/reasoning candidates that map cleanly to L200:
  - `6` languages: `arb_Arab`, `ben_Beng`, `hin_Deva`, `ind_Latn`,
    `kan_Knda`, `jpn_Jpan`.
- Newly found candidates that do not currently map cleanly to L200:
  - Chinese sources are strong, but Chinese is absent from the current L200 map.
  - Telugu is available as native-script Telugu candidate data, but current L200
    uses `tel_Latn`, so this is a script-mismatch candidate.
  - Tamil appears in InfoBay's full-corpus language list, but no verified HF
    Tamil STEM dataset page was found in this pass.

Therefore, the practical L200 non-English STEM/reasoning candidate count is:

```text
5 post-training languages from Nemotron-SFT-Multilingual-v1
+ 6 newly found candidate languages
= 11 non-English L200 languages with some STEM/reasoning candidate data
```

This is not the same as 11 accepted training sources. The InfoBay entries are
mostly sample/gated previews and need full-corpus licensing before they can be
counted as usable training data.

## Newly Found Sources

| Source ID | Language mapping | Stage | Status | Notes |
| --- | --- | --- | --- | --- |
| `infobay_arabic_stem_textbook` | `arb_Arab` | Stage 2 candidate | sample/gated | Arabic STEM educational text from textbooks; full corpus requires separate licensing. |
| `infobay_hindi_stem_textbook` | `hin_Deva` | Stage 2 candidate | sample/gated | Hindi textbook sample; full corpus claims larger multilingual textbook coverage. |
| `infobay_hindi_stem_qa` | `hin_Deva` | Stage 4 candidate | sample/gated | Hindi STEM MCQA; better for SFT/eval than base pretraining. |
| `infobay_bahasa_stem_textbook` | `ind_Latn` candidate | Stage 2 candidate | sample/gated | Needs confirmation that "Bahasa" maps to Indonesian. |
| `infobay_kannada_stem_textbook` | `kan_Knda` | Stage 2 candidate | sample/gated | Kannada textbook sample. |
| `infobay_bengali_stem_textbook` | `ben_Beng` | Stage 2 candidate | sample/gated | Found through InfoBay collection; verify card and full license. |
| `infobay_telugu_stem_textbook` | `tel_Telu` candidate | Stage 2 candidate | sample/gated | Current L200 has `tel_Latn`, so native-script use requires script-policy decision. |
| `swallow_nemotron_post_training_v1` | `jpn_Jpan` | Stage 4 | planned | Japanese/English math, code, and STEM post-training data. |
| `automathtext_v2` | Chinese | Stage 2 candidate | research | English/Chinese math/STEM/reasoning; useful if Chinese is added to L200. |
| `opencsg_chinese_cosmopedia` | Chinese | Stage 2 candidate | research | 60B-token synthetic Chinese textbook-style data. |
| `ultradata_math` | Chinese/English | Stage 2 candidate | research | 290B+ token math pretraining candidate with progressive quality tiers. |
| `opencsg_fineweb_edu_chinese_v2_2` | Chinese | Stage 1/2 candidate | planned | Chinese educational web. Already in source inventory. |
| `baai_cci4_m2_base` | Chinese/English | Stage 2 candidate | research | Includes math/code/books/wiki/arxiv components. |
| `baai_cci4_m2_cot` | Chinese/English | Stage 4 candidate | research | CoT reasoning enhancement data; keep separate from base pretraining. |
| `finepdfs` | multilingual | Stage 2 candidate | research | Large PDF corpus; science/law domains are prominent, but per-language STEM extraction must be measured. |
| `scilad` | multilingual scientific publications | Stage 2 candidate | research | Large transparent scientific-language dataset candidate; exact public data access/language split must be verified. |
| `common_corpus_openscience` | multilingual | Stage 2 candidate | research | Open-license academic/science slice; preserve license/provenance. |

## Decision

Do not mark these as accepted L200 training data yet.

Immediate next step is to build a source-card availability/audit table for the
new entries:

1. access status,
2. full-corpus license status,
3. sample/full size,
4. language-script mapping,
5. domain labels: math, physics, chemistry, biology, engineering, code, general
   education,
6. contamination risk,
7. whether it is base-pretraining text or post-training QA/SFT.

Only after that should `configs/data_sources/l200_hq_source_policy.json` include
them as exact L200 sources.
