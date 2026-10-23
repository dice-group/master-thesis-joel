# Stage 3 data: K500 selection, acquisition and decontamination

Status: 2026-10-23. Follows [plan.md](plan.md) section 2 and
[`docs/multilingual_corpus_strategy.md`](../multilingual_corpus_strategy.md).

## K500 language set

- Map: `configs/language_groupings/stage3_fw2_k500.json`
  (`language_set_sha256` `299a98cb…ab994e`), inventory:
  `configs/stage3/data/k500_inventory_v1.csv`, selection config:
  `configs/stage3/data/k500_selection_v1.json`.
- Rule: the frozen thesis K200 map is the exact ordered prefix. The next 300
  languages follow K200's own availability policy on the pinned FineWeb2
  inventory (`0c6e6fbc…`): one script per ISO-639-3 code (highest train word
  count), ISO codes already in K200 excluded, `und_*` excluded, at least 200
  train documents, pinned rehydration weights required (fail-closed
  acquisition), ranked by train documents, then words, then subset id.
- Regenerate or check:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.stage3.language_selection \
  --config configs/stage3/data/k500_selection_v1.json [--check]
```

The source-lock metadata it reads is materialized first with
`multilingual_megatron.pipeline.stages.sampling.tools.materialize_fineweb_v2_source_lock`
into `outputs/stage3_data/source_lock`.

| Cohort | Languages | Median train UTF-8 | Min train UTF-8 | Min docs | Bible-dominant (>= 0.5) |
|---|---:|---:|---:|---:|---:|
| K200 | 200 | 935 MB | 4.6 MB | 2,573 | 1 |
| K500 additions | 300 | 6.5 MB | 0.9 MB | 810 | 151 |

The 300 additions hold 3.37 GB of text in total (roughly 0.8B tokens), all in
the very-low tier (< 100 MB). Scripts: 258 Latin, 22 Cyrillic, 20 other.
Largest families: Niger-Congo 56, Austronesian 43, Indo-European 37.

## Long-tail source decision: FineWeb2 only

Sizes for alternative sources are pinned in
`configs/data_sources/stage3_tail_source_sizes_v1.json`
(`experiments.stage3.tail_source_sizes`, file metadata only).

| Source | Revision | Coverage of the 300 additions |
|---|---|---|
| GlotCC-V1 | `9ad140b6` | Exceeds FineWeb2 for 1 of 300 languages |
| MADLAD-400 clean | `9d886a76` | Present for 99 of 300. Above FineWeb2 for 25 under an assumed 3x gzip ratio (estimate, not measured), 6 by more than 2x |

MADLAD adds about 3.4 GB over FineWeb2 for the additions, dominated by
`kaa` (about 3.1 GB estimated versus 11.8 MB in FineWeb2), which needs a
language-ID audit before use. The tail is thin because web text for these
languages is scarce, not because FineWeb2 is missing it. MADLAD is therefore
a targeted supplement candidate for a handful of languages, not a fix; it
stays out of the ablation corpus.

## Acquisition (bootstrap)

`configs/stage3/data/k500_bootstrap_v1.json` runs the frozen thesis tool
`bootstrap_fineweb_v2` unchanged, with the thesis bootstrap settings (seed 42,
30% validation candidate reserve, 10k documents / 64 MiB per language, 1k
calibration documents). Tail languages below the target are read in full.

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.stage3.data_bootstrap \
  --config configs/stage3/data/k500_bootstrap_v1.json --submit [--start-at worker]
```

- Metadata preflight: completed on 2026-10-23 for all 500 languages
  (499 FineWeb2 + English FineWeb).
- Worker array and merge: Slurm jobs 3818141 (0-499%32) and 3818142,
  2026-10-23. The %32 throttle was lifted after tasks 0-31 completed
  (`scontrol update ArrayTaskThrottle=0`). All 500 tasks and the merge
  completed; the merge hash-verified every language.

| Cohort | Acquisition status | Documents | UTF-8 | Validation candidates | Train/validation overlap |
|---|---|---:|---:|---:|---:|
| K200 | 172 targets reached, 28 inventory exhausted | 3,336,551 | 13.8 GB | 999,017 | 0 |
| K500 additions | 300 read in full | 788,615 | 3.37 GB | 236,432 | 0 |

The additions' acquired bytes equal the inventory total and every
fully read language matches its inventory document count.

The production-size acquisition and final token quotas follow the thesis flow
after the P1 tokenizer is frozen.

## Decontamination

`configs/stage3/data/decontamination_v1.json` indexes FLORES+ dev/devtest
(`e707e62e`, 450 files) and Belebele passages, questions and answers
(`7899cdfa`, 122 files) after normalization (NFKC, casefold, collapsed
whitespace): every 50-character window, plus 20-character windows wherever at
least 80% of the window is Han or Kana. Index: 50.4M unique hashes,
`ae6dbbc3…`. 1.4% of FLORES+ segments (6,086) are shorter than any window.
A document is flagged at 2 or more matching windows sampled every 5
characters.

Window-policy history (all on real FineWeb2 documents):

| Policy | Injected FLORES+ caught | Clean flagged | Real-scan issue |
|---|---:|---:|---|
| 50 characters | 96/100 except Han 3/25 | 0/100 | short Han sentences missed |
| 60 UTF-8 bytes | 96/100 | 0/100 | 22-39% of Georgian, Tamil, Malayalam, Tibetan documents flagged on stock phrases |
| 50 characters + 20 for Han/Kana windows (adopted) | 92/100 | 0/100 | none found |

Adopted-policy controls: Afrikaans 25/25, Thai 25/25, Chinese 21/25 and
Amharic 21/25 (misses are sentences shorter than one window).

### K500 bootstrap scan result

Slurm array 3819224, one task per language. Summary:
`outputs/stage3_data/k500_bootstrap_v1/decontamination/summary.json`. Each
report binds the index hash and the hashes of the scanned files.

| Cohort | Documents | Flagged | Rate |
|---|---:|---:|---:|
| K200 | 3,336,551 | 69 | 0.002% |
| K500 additions | 788,615 | 17 | 0.002% |

31 languages have any flag; the highest rate is `tsn_Latn` at 0.21%
(13/6,129). Inspected matches are mostly long named entities such as the
UNESCO full name in Swahili, Kinyarwanda and Tibetan, plus some shared
religious text in Setswana. Flagged documents are dropped. That is
conservative, but it costs 0.002% of documents.

SMOL test splits and Bible/PBC evaluation texts are not indexed yet.

## Evaluation caveat for Bible-dominant languages

151 of the 300 additions are at least 50% Bible text. Bible-based held-out
evaluation (PBC/eBible) is not independent of their training text. Report
these languages with FineWeb2 held-out documents and FLORES+ where available,
and flag them in every per-tier result.

## Tests

`tests/suites/stage3_active.txt`: selection, decontamination and launcher
contracts.
