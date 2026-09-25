# Qwen-Style L201 Data Schedule

> Historical document. Referenced retired profiles, tools, and files are available
> at Git revision `cc245086924aa88bc78bb4f8407ef35cc72bd5b1`. Recover an individual file with
> `git show cc245086924aa88bc78bb4f8407ef35cc72bd5b1:<path>`, or use a separate checkout of that revision
> to run these historical commands. They are not current launch instructions.

Date: 2026-06-01

## Reference

The [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) reports a
three-stage pretraining schedule:

- Stage 1 general pretraining: more than `30T` tokens at 4K context;
- Stage 2 reasoning/quality pretraining: about `5T` higher-quality tokens,
  with increased STEM, coding, reasoning, and synthetic data;
- final long-context stage: high-quality long-context data to extend context.

The public report gives the Stage 1 and Stage 2 token budgets, but does not
publish exact source-level percentages inside the Stage 2 quality mix.

For this repo, the actionable ratio is therefore:

```text
Stage 1 : Stage 2 = 30T : 5T = 6 : 1
Stage 2 share of Stage 1+2 = 5 / 35 = 14.2857%
```

## L201 10B Translation

For a 10B-token L201 run:

- Stage 1 general foundation: `8,571,428,571` estimated tokens;
- Stage 2 quality refinement: `1,428,571,429` estimated tokens.

The corresponding configs are:

- `configs/corpus_blends/l201_qwen_stage1_general_alpha03_8571m.json`
- `configs/corpus_blends/l201_qwen_stage2_quality_alpha03_1429m.json`

## Mixture Policy

Stage 1 remains broad and multilingual:

- FineWeb2 fallback for all 201 languages;
- HQ multilingual web/reference data where available;
- Wikimedia/reference text once its availability rows and materializer are
  integrated;
- current math/STEM HQ data capped at `10%` per language.

Stage 2 deliberately shifts toward quality/refinement:

- larger budget than the Nemotron-style 6% refinement stage;
- current math/STEM/reasoning HQ data allowed up to `50%` per language;
- HQ reference/general data retained;
- FineWeb2 fallback retained as ballast so the stage does not become
  English/math-only.

This is a Qwen-style schedule, not a Qwen-exact source mixture. The exact
inside-Stage-2 domain percentages are not disclosed publicly, so the repo uses
the disclosed stage-size ratio and a conservative per-language STEM cap that
can be ablated.

## Current Limitation

The actual current `hq_stem` share remains constrained by available integrated
sources. Raising the Stage 2 cap permits more quality refinement, but the
planner cannot allocate non-existent non-English STEM data. Adding Wikimedia,
Wikibooks, Wikisource, textbooks, code, and more multilingual STEM sources will
increase the useful Stage 2 quality mass.

## Generated Plan Checks

The generated Qwen-style plans pass the current planner invariants:

- Stage 1 plan:
  - planned estimated tokens: `8,571,428,571`
  - HQ reference/general: `3,881,385,645`
  - HQ STEM/reasoning/math: `42,857,142`
  - FineWeb2 fallback: `4,647,185,784`
  - unfilled: `0`
  - max per-language STEM share: `10%`
- Stage 2 plan:
  - planned estimated tokens: `1,428,571,429`
  - HQ reference/general: `614,159,148`
  - HQ STEM/reasoning/math: `35,714,285`
  - FineWeb2 fallback: `778,697,996`
  - unfilled: `0`
  - max per-language STEM share: `50%`

The small pilot samples were regenerated with `--include-gated`:

- Stage 1 1M pilot:
  - emitted documents: `1,676`
  - emitted estimated tokens: `1,518,843`
  - target source-class tokens: FineWeb2 `542,176`, HQ reference `452,829`,
    HQ STEM `5,000`
  - emitted source-class tokens: FineWeb2 `952,270`, HQ reference `558,041`,
    HQ STEM `8,532`
- Stage 2 1M pilot:
  - emitted documents: `1,685`
  - emitted estimated tokens: `1,530,728`
  - target source-class tokens: FineWeb2 `545,084`, HQ reference `429,913`,
    HQ STEM `25,000`
  - emitted source-class tokens: FineWeb2 `955,719`, HQ reference `547,445`,
    HQ STEM `27,564`

Both samples finished with `218` OK rows and `2` gated-access-pending rows.
The pending rows are still the NVIDIA Nemotron CC v2/v2.1 high-quality shards.

## Full Materialization Check

Full Qwen-style stage materialization was run to disk with row-level upsampling
enabled. This is necessary because the language plan intentionally allows
low-resource FineWeb2 rows to repeat documents up to the configured repeat
factor.

Artifacts:

- Stage 1 data: `outputs/data_prep/l201_qwen_stage1_general_alpha03_full/`
- Stage 1 audit: `reports/data_prep/l201_qwen_stage1_general_alpha03_full_audit.json`
- Stage 2 data: `outputs/data_prep/l201_qwen_stage2_quality_alpha03_full/`
- Stage 2 audit: `reports/data_prep/l201_qwen_stage2_quality_alpha03_full_audit.json`

Stage 1 full materialization:

- requested estimated tokens: `8,571,428,571`
- emitted estimated tokens: `8,323,095,299`
- emitted documents: `10,976,485`
- JSONL language shards: `201`
- row statuses: `218` OK, `2` gated-access-pending
- missing estimated tokens: `248,333,272`, attributable to the two gated
  Nemotron CC v2/v2.1 rows
- intentional FineWeb2 upsampled tokens: `153,326,702`

Stage 2 full materialization:

- requested estimated tokens: `1,428,571,429`
- emitted estimated tokens: `1,406,420,256`
- emitted documents: `1,816,923`
- JSONL language shards: `201`
- row statuses: `218` OK, `2` gated-access-pending
- missing estimated tokens: `22,151,173`, attributable to the two gated
  Nemotron CC v2/v2.1 rows
- intentional FineWeb2 upsampled tokens: `1,236,715`

Both full materializations have no remaining non-gated shortfall rows.
