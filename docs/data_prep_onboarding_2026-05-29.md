# Data Prep Onboarding - 2026-05-29

## Scope

Repo: `/local/joeldag/repos/megatron_brdige/data_preparation/multilingual-megatron-study`

Branch: `data_prep`

This branch should be treated as the corpus-construction lane for the thesis
pretraining study. The immediate goal is not another architecture sweep. It is
to make a reproducible, auditable, high-quality multilingual corpus pipeline
that can support the fixed-data scaling-law experiments and later architecture
comparisons.

## Thesis Design Readout

The proposal defines two objectives:

1. Fit a multilingual MoE scaling law over active parameters, training tokens,
   expert capacity, and language count.
2. Use the fitted law to compare a small set of modern MoE recipes under
   matched active compute.

For data preparation, the key constraint is that the scaling-law study freezes
data, tokenizer, sampling, routing, schedule, and evaluation protocol. The data
pipeline therefore has to produce stable corpus releases and manifests before
serious training. The core language-count axis is `K={1,16,50,200}`, with the
200-language tier as the first serious multilingual milestone and 500+ languages
as the target-scale direction.

The architecture comparison phase is frontier-inspired but still controlled:
Stage 1 is broad multilingual coverage; Stage 2 increases higher-quality STEM,
math, code, reasoning, and native high-quality data; Stage 3 is long context.
This should not turn into an uncontrolled data-mixture sweep.

## Repo Design Readout

Canonical data-prep docs:

- `docs/multilingual_corpus_strategy.md`
- `docs/dataset_construction_plan.md`
- `docs/multilingual_data_source_inventory.md`
- `docs/sampling_technique.md`

Current code path:

```text
source inventory
-> source/language availability
-> corpus blend manifest
-> sampled release shards
-> sampled release audit
-> tokenizer training
-> Megatron GPT bin/idx tokenization
-> megatron_data_manifest.json
-> Bridge training
```

Key scripts:

- `pipeline_tools/build_source_availability.py`
- `pipeline_tools/build_corpus_manifest.py`
- `pipeline_tools/sample_corpus_release.py`
- `pipeline_tools/audit_corpus_release.py`
- `pipeline_tools/build_fineweb_sampling_plan.py`
- `pipeline_tools/train_hf_tokenizer.py`
- `pipeline_tools/preprocess_megatron_gpt.py`

The fixture corpus-blend path is already functional as standalone tooling. I
validated it into `/tmp/mbs_fixture_*`:

```bash
python3 pipeline_tools/build_source_availability.py \
  --source-inventory configs/data_sources/source_inventory.json \
  --corpus-blend configs/corpus_blends/fixture_capability_anchor_4lang.json \
  --output-json /tmp/mbs_fixture_availability.json \
  --output-tsv /tmp/mbs_fixture_availability.tsv

python3 pipeline_tools/build_corpus_manifest.py \
  --source-inventory configs/data_sources/source_inventory.json \
  --corpus-blend configs/corpus_blends/fixture_capability_anchor_4lang.json \
  --availability-json /tmp/mbs_fixture_availability.json \
  --language-map configs/pg_language_groupings/bridge_smoke_4lang.json \
  --output-json /tmp/mbs_fixture_corpus_manifest.json \
  --output-plan-tsv /tmp/mbs_fixture_sampling_plan.tsv

python3 pipeline_tools/sample_corpus_release.py \
  --source-inventory configs/data_sources/source_inventory.json \
  --corpus-manifest /tmp/mbs_fixture_corpus_manifest.json \
  --output-dir /tmp/mbs_fixture_release \
  --fail-on-missing \
  --fail-on-shortfall

python3 pipeline_tools/audit_corpus_release.py \
  --manifest /tmp/mbs_fixture_release/manifest.json \
  --output-json /tmp/mbs_fixture_audit.json \
  --output-tsv /tmp/mbs_fixture_audit.tsv
```

Result: 32 emitted fixture documents, 4 languages, 2 sources, audit pass.

## Current Branch Blockers

The `thesis_fw2_data_prep.json` profile family references language maps and
metadata that are not checked in:

- `configs/pg_language_groupings/thesis_fw2_k001.json`
- `configs/pg_language_groupings/thesis_fw2_k016.json`
- `configs/pg_language_groupings/thesis_fw2_k050.json`
- `configs/pg_language_groupings/thesis_fw2_k200.json`
- `configs/pg_language_groupings/thesis_fw2_language_sets.tsv`

Only these language maps are currently present:

- `configs/pg_language_groupings/bridge_smoke_4lang.json`
- `configs/pg_language_groupings/12_languages_grouping.json`
- `configs/pg_language_groupings/72_languages_grouping.json`
- `configs/pg_language_groupings/200_languages_grouping.json`
- `configs/pg_language_groupings/empty_grouping.json`

The full pipeline dry-run currently fails in this local sandbox before stage
planning because profile runtime env points `TMPDIR` to
`/scratch/hpc-prf-merlin/shared_cache/tmp`, and `/scratch` is not mounted here.
This is probably valid on the cluster but needs a local-safe profile or temp
override for workstation validation.

`pipeline_tools/validate_repo_config.py` is stale for this branch. It still
checks removed/legacy paths such as `configs/run_manifest.yaml`,
`scripts/comparison/run_multilingual_ablation.sh`, and old clustering files
under `data_prep/clustering/two_stage_clustering/`.

## FineWeb2 Availability Notes

The current FineWeb2 availability file is
`data_prep/base_data/fineweb2-language-distribution.csv`.

Observed counts:

- CSV rows: 5098
- `train` rows: 3780
- `train` rows ending in `_removed`: 1868
- `train` rows starting with `und_`: 43
- usable train rows after excluding `_removed` and `und_*`: 1869

The generic `build_source_availability.py` currently includes `_removed` rows
when reading this CSV. This is acceptable only if downstream language maps never
select those labels. For source inventory and availability reports, it should
prefer an explicit exclusion policy for `_removed` and `und_*`, while optionally
preserving them in audit-only outputs.

Using the checked-in `configs/pg_language_groupings/200_languages_grouping.json`
with the current alpha-smoothed FineWeb2 planner:

```bash
python3 pipeline_tools/build_fineweb_sampling_plan.py \
  --availability-csv data_prep/base_data/fineweb2-language-distribution.csv \
  --language-map configs/pg_language_groupings/200_languages_grouping.json \
  --target-docs-per-language 12000 \
  --fairness-policy alpha_smoothing \
  --alpha 0.3 \
  --split train \
  --fail-on-missing \
  --output-plan-csv /tmp/mbs_fineweb200_plan.csv \
  --output-report-json /tmp/mbs_fineweb200_report.json \
  --output-availability-tsv /tmp/mbs_fineweb200_availability.tsv
```

Result: 200 languages, 2,397,756 planned documents, 195 `ok` rows, 5 capped by
availability:

- `kmr_Cyrl`: 876 available vs 1040 target
- `ory_Latn`: 1319 available vs 1774 target
- `rmy_Cyrl`: 436 available vs 1427 target
- `tuk_Arab`: 328 available vs 736 target
- `zsm_Arab`: 12 available vs 238 target

This means the existing K=200 set is usable for an alpha-smoothed plan, but the
low-availability languages must be called out in the release manifest and audit.

## Latest Qwen/Nemotron Data Lessons

Latest Qwen sources checked:

- Qwen3 Technical Report: https://arxiv.org/abs/2505.09388
- Qwen3 official blog: https://qwenlm.github.io/blog/qwen3/
- Qwen3.5-Omni Technical Report: https://arxiv.org/abs/2604.15804
- Qwen3-Coder-Next Technical Report: https://arxiv.org/abs/2603.00729

For this text-pretraining data branch, Qwen3 remains the most relevant general
LLM recipe. It reports roughly 36T tokens across 119 languages/dialects. The
important data-prep lessons are: web is not enough; PDF-like documents were
extracted and improved with prior Qwen models; math/code synthetic data were
used; and pretraining was staged into broad foundation, higher-quality
STEM/code/reasoning, and long-context phases. Qwen3.5-Omni and Qwen3-Coder-Next
are newer, but their direct lessons are modality/coding-specialized rather than
the main multilingual text corpus recipe.

Latest Nemotron sources checked:

- Nemotron 3 Super Technical Report: https://arxiv.org/abs/2604.12374
- Nemotron 3 family page: https://research.nvidia.com/labs/nemotron/Nemotron-3/
- Nemotron 3 Super page: https://research.nvidia.com/labs/nemotron/Nemotron-3-Super/
- Nemotron Nano 2 and pretraining dataset page: https://research.nvidia.com/labs/adlr/NVIDIA-Nemotron-Nano-2/
- Nemotron Nano 2 Technical Report: https://arxiv.org/abs/2508.14444
- Nemotron-4 340B Technical Report: https://arxiv.org/abs/2406.11704

For this branch, the most actionable Nemotron data lesson is that NVIDIA is
releasing usable capability-booster data families, not just model reports.
Nemotron Nano 2 released a 6.6T-token pretraining dataset collection including
Nemotron-CC-v2, Nemotron-CC-Math, code, SFT-style, and multilingual QA data.
Nemotron 3 and Super add updated released data, specialized synthetic datasets,
and recipe references. These should be modeled as gated capability sources in
the source inventory, not as the multilingual coverage backbone.

## Prepared Next Steps

1. Freeze the thesis language maps:
   - either add `thesis_fw2_k001/k016/k050/k200.json` and
     `thesis_fw2_language_sets.tsv`,
   - or repoint `thesis_fw2_data_prep.json` to the checked-in grouping files.
2. Add local-safe data-prep dry-run profiles or profile overrides for `/tmp`
   temp/cache paths.
3. Update `source_inventory.json` from fixture/planned entries into real gated
   sources: FineWeb2, Nemotron released data, The Stack v2, Nemotron-CC-Math,
   FineMath, OpenWebMath, HPLT, CulturaX, GlotCC, MADLAD-400, and DCAD-2000.
4. Add explicit FineWeb2 availability filtering for `_removed` and `und_*`
   labels.
5. Build frozen corpus manifests for at least:
   - capability-anchored 200-language proxy,
   - multilingual-heavy 200-language proxy,
   - balanced-frontier 200-language proxy.
6. Add release audit outputs that report source/domain shares, token counts,
   capped languages, up/downsampling extremes, dedup state, and contamination
   plumbing status before any large sampling run.
