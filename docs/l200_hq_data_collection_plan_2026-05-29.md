# L200 HQ Data Collection Plan

Date: 2026-05-29

This plan fixes the data policy for the first serious 200-language corpus:

```text
For each L200 language:
  1. use accepted native/high-quality sources when available;
  2. add curated reference text such as Wikimedia when available;
  3. probe broad high-quality multilingual corpora;
  4. if no better source is accepted, use available FineWeb2 train data.
```

The active language set is
`configs/pg_language_groupings/200_languages_grouping.json`. It contains 200
language-script IDs. Every one has a FineWeb2 train row in
`data_prep/base_data/fineweb2-language-distribution.csv`, so FineWeb2 is a
guaranteed coverage floor. It is not the target quality level.

Generated plan files:

- `configs/data_sources/l200_hq_source_policy.json`
- `reports/data_prep/l200_hq_source_plan.json`
- `reports/data_prep/l200_hq_source_plan.tsv`

For the follow-up search focused specifically on non-English STEM, math,
physics, and reasoning data, read
`docs/non_english_stem_dataset_search_2026-06-01.md`.

Regenerate the report with:

```bash
python3 pipeline_tools/build_l200_hq_source_plan.py \
  --output-json reports/data_prep/l200_hq_source_plan.json \
  --output-tsv reports/data_prep/l200_hq_source_plan.tsv \
  --repo-root .
```

## Current L200 Coverage State

Before broad-source discovery, exact native/HQ mappings cover 20 of 200
languages. The remaining 180 are marked as FineWeb2-primary fallback for now.
This is expected: the exact map only includes sources whose language coverage is
known and cleanly mapped to the current L200 IDs.

Exact HQ/native source languages:

- `arb_Arab`: FineWeb2-HQ, ArabicWeb24
- `ces_Latn`: FineWeb2-HQ, Occiglot FineWeb
- `dan_Latn`: FineWeb2-HQ
- `deu_Latn`: FineWeb2-HQ, Occiglot FineWeb
- `ell_Grek`: FineWeb2-HQ, Occiglot FineWeb
- `eng_Latn`: FineWeb-Edu, Nemotron-CC, Dolma, DCLM, FineMath,
  OpenWebMath, SwallowMath-v2, Nemotron math/specialized data
- `fra_Latn`: FineWeb2-HQ, Occiglot FineWeb
- `hun_Latn`: FineWeb2-HQ
- `ind_Latn`: FineWeb2-HQ
- `ita_Latn`: FineWeb2-HQ, Occiglot FineWeb
- `jpn_Jpan`: FineWeb2-HQ
- `nld_Latn`: FineWeb2-HQ, Occiglot FineWeb
- `pol_Latn`: FineWeb2-HQ, Occiglot FineWeb
- `por_Latn`: FineWeb2-HQ, Occiglot FineWeb
- `rus_Cyrl`: FineWeb2-HQ
- `slk_Latn`: Occiglot FineWeb
- `spa_Latn`: FineWeb2-HQ, Occiglot FineWeb
- `swe_Latn`: FineWeb2-HQ
- `tur_Latn`: FineWeb2-HQ
- `vie_Latn`: FineWeb2-HQ

Lowest FineWeb2 fallback counts currently flagged by the generated report:

| Language | FineWeb2 train docs | Note |
| --- | ---: | --- |
| `zsm_Arab` | 12 | very weak fallback |
| `tuk_Arab` | 328 | very weak fallback |
| `rmy_Cyrl` | 436 | very weak fallback |
| `kmr_Cyrl` | 876 | weak fallback |
| `ory_Latn` | 1,319 | weak fallback |
| `ron_Cyrl` | 1,906 | weak fallback |
| `crh_Cyrl` | 2,576 | weak fallback |
| `mal_Latn` | 3,434 | weak fallback |
| `tam_Latn` | 4,828 | weak fallback |

These languages should be searched first in HPLT 3.0, Wikimedia, GlotCC,
MADLAD-400, CulturaX, DCAD-2000, OPUS/parallel corpora, and language-specific
sources before accepting the FineWeb2 floor.

## Sources To Harvest First

### Native/HQ Web And Reference Text

- [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ):
  high-quality web for 20 language editions. Use when the language maps cleanly
  to an L200 ID.
- [HPLT 3.0](https://huggingface.co/datasets/HPLT/HPLT3.0): 198
  language-script combinations with quality-sorted shards and rich metadata.
  Use top quality bins first and preserve provenance, LID, PII, and register
  labels.
- [Occiglot FineWeb](https://huggingface.co/datasets/occiglot/occiglot-fineweb-v1.0):
  heavily cleaned web for German, Spanish, French, Portuguese, Italian, Dutch,
  Greek, Polish, Czech, and Slovak.
- [ArabicWeb24](https://huggingface.co/datasets/lightonai/ArabicWeb24):
  cleaned/deduplicated Arabic web. Map to `arb_Arab` first; Arabic dialect
  assignment needs LID audit.
- Wikimedia dumps: use Wikipedia/Wikibooks/Wikisource as curated native
  reference floor when edition quality and licensing pass.
- [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX), MADLAD-400,
  GlotCC, and DCAD-2000: use as discovery and rescue pools, not blind mixture
  defaults.

### Reasoning, STEM, Math, And Code

Most open high-quality reasoning/STEM data is English or code-heavy. Include it
as capability data, not as a substitute for the 200-language natural-language
balance.

- NVIDIA Nemotron math/code/specialized sources:
  `nvidia/Nemotron-CC-Math-v1`, `nvidia/Nemotron-CC-Code-v1`,
  `nvidia/Nemotron-Pretraining-Code-v2`,
  `nvidia/Nemotron-Pretraining-Specialized-v1`.
- [SwallowMath-v2](https://huggingface.co/datasets/tokyotech-llm/swallow-math-v2):
  Apache-2.0 English math reasoning corpus. The current dataset card marks it
  as English, so it must not be counted as native Japanese data.
- [SwallowCode-v2](https://huggingface.co/datasets/tokyotech-llm/swallow-code-v2):
  Apache-2.0 code corpus with repository/path/license metadata.
- [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) and
  [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math):
  open math sources.
- [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2):
  code source; filter by license and deduplicate by repository/file.

### Multilingual Post-Training Data

Do not mix these into base pretraining. Keep them for Stage 4.

- [Nemotron-SFT-Multilingual-v1](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Multilingual-v1):
  translated math/code/STEM SFT data for German, Spanish, French, Italian,
  Japanese, and Chinese. In current L200, this maps to `deu_Latn`, `spa_Latn`,
  `fra_Latn`, `ita_Latn`, and `jpn_Jpan`.
- [Aya Collection](https://huggingface.co/datasets/CohereForAI/aya_collection):
  multilingual instruction/QA collection. Use after eval-overlap filtering.
- [xP3](https://huggingface.co/datasets/bigscience/xP3): multilingual prompted
  task data. Use only after decontamination.

## Collection Order

1. Freeze the L200 list from `configs/pg_language_groupings/200_languages_grouping.json`.
2. For every source in `configs/data_sources/source_inventory.json`, record
   access/license status and whether data can be used for thesis training.
3. Build availability adapters for:
   - HPLT 3.0 maps,
   - Wikimedia dump sizes,
   - Occiglot FineWeb,
   - ArabicWeb24,
   - Nemotron/FineMath/OpenWebMath/Stack sources,
   - CulturaX/MADLAD/GlotCC/DCAD coverage pools.
4. For each L200 language, select sources in priority order:
   - exact native/HQ source,
   - accepted discovered source,
   - Wikimedia reference floor,
   - FineWeb2 fallback.
5. Run cross-source deduplication before sampling. FineWeb2-HQ, HPLT, CulturaX,
   Occiglot, MADLAD, GlotCC, and FineWeb2 overlap substantially.
6. Emit the frozen release manifest with source/domain/language weights,
   per-language document/token counts, source versions, license notes, quality
   filters, dedup/decontamination status, and tokenizer audit status.

## Decision Rules

- A source is not accepted just because it is large. It must pass access,
  license, language mapping, sample quality, dedup, and contamination gates.
- Native language data beats translated data for Stage 1 unless the native data
  is too noisy.
- Translated reasoning/STEM data is useful, but it belongs in a separate Stage 4
  or explicitly labeled Stage 2 ablation.
- English math/code/STEM data is valuable as a global capability anchor, but it
  must not hide weak low-resource language coverage.
- If a language remains FineWeb2-only, report that openly in the manifest.
