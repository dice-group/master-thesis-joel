# ATLAS K12 language-composition selection v1

Status: **passed**

This receipt derives compact and diverse K12 arms from the exact ATLAS 50v0 frame. English is fixed, all 66 within-set pairs contribute to each score, and the arms are resource-matched to the existing ATLAS K12 mixture.
Each normalized distance score maps the exact resource-feasible minimum to 0 and maximum to 1 for that axis; these values are not statistical z-scores.

## Selected arms

| Arm | Languages | Typology norm. | Genealogy norm. | Script norm. | English share | Effective K |
|---|---|---:|---:|---:|---:|---:|
| reference | deu_Latn, eng_Latn, spa_Latn, fra_Latn, hin_Deva, ita_Latn, jpn_Jpan, pol_Latn, por_Latn, rus_Cyrl, vie_Latn, cmn_Hani | 0.531086 | 0.590796 | 0.485714 | 0.193768 | 9.832077 |
| compact | cat_Latn, deu_Latn, eng_Latn, spa_Latn, fra_Latn, ita_Latn, jpn_Jpan, nld_Latn, por_Latn, ron_Latn, rus_Cyrl, cmn_Hani | 0.157569 | 0.081853 | 0.257143 | 0.192964 | 9.841139 |
| diverse | arb_Arab, eng_Latn, spa_Latn, fra_Latn, jpn_Jpan, kor_Hang, nld_Latn, pol_Latn, rus_Cyrl, tha_Thai, vie_Latn, cmn_Hani | 0.686178 | 0.696432 | 0.857143 | 0.198334 | 9.708959 |

## Primary gates

- PASS — `primary_frame:primary_direction:typology`
- PASS — `primary_frame:primary_tertiles:typology`
- PASS — `primary_frame:primary_direction:genealogy`
- PASS — `primary_frame:primary_tertiles:genealogy`
- PASS — `primary_frame:primary_direction:script`
- PASS — `primary_frame:primary_tertiles:script`
- PASS — `primary_frame:secondary_direction:typology`
- PASS — `primary_frame:secondary_direction:genealogy`
- PASS — `persian_excluded:primary_direction:typology`
- PASS — `persian_excluded:primary_tertiles:typology`
- PASS — `persian_excluded:primary_direction:genealogy`
- PASS — `persian_excluded:primary_tertiles:genealogy`
- PASS — `persian_excluded:primary_direction:script`
- PASS — `persian_excluded:primary_tertiles:script`
- PASS — `persian_excluded:secondary_direction:typology`
- PASS — `persian_excluded:secondary_direction:genealogy`
- PASS — `primary_frame:resource_feasibility`
- PASS — `persian_excluded:resource_feasibility`
- PASS — `distance_coverage`
- PASS — `zero_gap_optimality`

## Natural overlap

- `compact_vs_reference`: intersection=9, Jaccard=0.600000.
- `diverse_vs_reference`: intersection=8, Jaccard=0.500000.
- `compact_vs_diverse`: intersection=7, Jaccard=0.411765.

## Persian-excluded sensitivity

- Compact: cat_Latn, deu_Latn, eng_Latn, spa_Latn, fra_Latn, ita_Latn, jpn_Jpan, nld_Latn, por_Latn, ron_Latn, rus_Cyrl, cmn_Hani
- Diverse: arb_Arab, eng_Latn, spa_Latn, fra_Latn, jpn_Jpan, kor_Hang, nld_Latn, pol_Latn, rus_Cyrl, tha_Thai, vie_Latn, cmn_Hani
- Compact Jaccard with primary: 1.000000
- Diverse Jaccard with primary: 1.000000

## Claim boundary

These are operationally **compact** and **diverse** sets under the pinned typology, genealogy, script, FineWeb/FineWeb2 availability, official rehydration, and alpha-0.3 pipeline. They do not identify a pure causal effect of linguistic structure. Corpus quality, topics, tokenizer fertility, and document availability remain downstream mediators or confounders.

Method references: [Ploeger et al.](https://aclanthology.org/2026.cl-1.7/), [Ng et al.](https://aclanthology.org/2026.eacl-srw.8/), [URIEL+](https://aclanthology.org/2025.coling-main.463/), and [DistaLs](https://aclanthology.org/2025.emnlp-demos.23/).
