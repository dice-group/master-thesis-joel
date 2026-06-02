# Sampling Technique

This document is the living plan for constructing pretraining corpora in this
repo. Keep it updated when we add sources, change mixture policy, or promote a
dataset variant.

## Intent

The pipeline is moving from multilingual LoRA-adapter extension toward
massively multilingual pretraining with Megatron Bridge. The dataset strategy
must therefore serve two goals at once:

- strong multilingual coverage, eventually 500+ languages, with early proxy
  tiers around 200 languages
- strong general model capability, especially English, code, math, STEM,
  reasoning, and long-context data

FineWeb2 remains an important multilingual backbone, but the default strategy
is not FineWeb2-only. We should test capability-anchored multilingual blends
against multilingual-heavy and balanced variants before scaling.

## Current Pipeline Fit

The existing pipeline already has the stage shape we need:

1. `sample`
2. `tokenize`
3. `audit`
4. `train`
5. `benchmark`
6. `baseline_eval`
7. `summary`

The new sampling layer should feed the existing tokenization and Bridge
training path. The root repo owns source selection, blend policy, sampling
manifests, and corpus audits. The `merlin_data_prep` submodule should remain
focused on scalable tokenization and shard planning unless a reusable
tokenization feature is genuinely missing.

## Sampling Architecture

The target architecture is:

1. Source inventory
   - A versioned registry of candidate sources.
   - Includes source id, source type, domain, role, license/access notes,
     language/text columns, and local or remote availability metadata.

2. Corpus blend spec
   - A small JSON policy file per experimental variant.
   - Defines source weights, language policy, target budget, upsampling policy,
     and dedup/decontamination expectations.

3. Source availability build
   - Counts or loads available documents/tokens by source and language.
   - For large sources this should use precomputed cluster-side availability
     tables, not full local scans.

4. Corpus manifest build
   - Resolves selected languages.
   - Allocates target documents or tokens per language and source.
   - Reports missing data, upsampling pressure, and source/domain shares.

5. Corpus release sampling
   - Materializes frozen sampled JSONL shards.
   - Adds source/domain metadata to each record.
   - Writes a release manifest consumed by later pipeline stages.

6. Corpus audit
   - Verifies emitted docs by language/source/domain.
   - Flags missing languages, extreme upsampling, unexpected source shares, and
     future dedup/decontamination status.

## Dataset Variants

Initial variants should use the same language set, tokenizer, model size, train
budget, and eval suite. Only the blend changes.

### Capability-Anchored

Purpose: preserve strong benchmark capability while adding multilingual breadth.

Expected role:

- high-quality English/general web
- math/STEM/reasoning data
- code data
- multilingual web backbone
- low-resource supplementation where needed

### Multilingual-Heavy

Purpose: maximize multilingual coverage and test whether capability survives
with a larger multilingual share.

Expected role:

- FineWeb2/HPLT/MADLAD/Glot-style coverage backbone
- smaller capability slice
- stronger low-resource smoothing

### Balanced-Frontier

Purpose: middle point between capability preservation and language coverage.

Expected role:

- substantial multilingual backbone
- substantial English/capability data
- moderate low-resource boosting

### Low-Resource-Boosted

Purpose: stress test underrepresented languages.

Expected role:

- stronger minimum allocation per language
- explicit upsampling caps
- audit-first handling for languages with tiny availability

### Domain-Heavy Reasoning

Purpose: test whether extra code/math/STEM/reasoning data improves proxy model
capability without unacceptable multilingual regression.

Expected role:

- high capability-domain share
- multilingual backbone kept large enough to preserve coverage

## Quality Order

For existing curated corpora:

1. load source-local metadata and filters
2. build availability tables
3. construct candidate mixture manifest
4. deduplicate across selected sources
5. decontaminate against eval sets
6. freeze sampled release
7. tokenize and audit
8. train proxy models
9. promote only winning variants

For raw web sources:

1. extract text
2. language identification
3. exact/fuzzy deduplication
4. quality classification/filtering
5. toxicity/safety and boilerplate filtering
6. source manifest
7. mixture sampling

Raw web cleaning should use proven tools such as DataTrove or NeMo Curator
where possible. It should not block the first proxy blends based on existing
curated corpora and precomputed availability.

## Implementation Plan

Phase 1: fixture-capable corpus blend mode

- add `configs/data_sources/source_inventory.json`
- add `configs/corpus_blends/*.json`
- add availability, manifest, sampling, and audit tools
- add `sample.source_type = "corpus_blend"`
- validate on local JSONL fixtures

Phase 2: first real proxy sources

- wire FineWeb2/DataTrove availability
- add one or more capability datasets with reliable local/HF access
- produce 4-language and 12-language proxy blends

Phase 3: 200-language proxy

- freeze 3-5 comparable corpus variants
- run identical tokenization/train/eval budgets
- promote based on multilingual and general-capability evals

Phase 4: 500+ language expansion

- add gap-filler sources for missing languages
- introduce stronger dedup/decontamination gates
- scale only promoted mixture families

## Current Implementation Notes

## Current T1 Chinchilla Decision

For the first real T1 architecture comparison, use one fixed dataset mixture
for all architectures:

- model scale: about 100M trainable parameters
- token budget: 2B training tokens
- sampling family: `balanced_frontier`
- initial architecture set:
  - `dense_gpt_fair_t1`
  - `generic_moe_fair_t1`
  - `qwen3_dense_fair_t1`
  - `qwen3_30b_a3b_moe_fair_t1`
  - `gemma3_fair_t1`

The reason to start with `balanced_frontier` is fairness: architecture
comparisons should change only the architecture while keeping data fixed.
Balanced-frontier is the middle policy between capability anchoring and
multilingual coverage, so it is the least biased first default.

The other sampling families remain active ablations:

- `capability_anchor`: check whether English/math/code quality preserves
  benchmark capability better.
- `multilingual_heavy`: check whether stronger multilingual share improves
  language coverage without collapsing general capability.
- `low_resource_boosted`: stress low-resource coverage and upsampling risk.
- `domain_heavy_reasoning`: stress math/code/STEM/reasoning density.

Do not run all five architectures across all five data variants as the first
2B pass. That would mix two questions and multiply the run matrix. The first
matrix should be five architectures on one balanced-frontier 2B release. Then
run data-mixture ablations on one dense baseline and one strongest sparse or
hybrid candidate.

The first implementation supports `local_jsonl` sources and manual availability
records. This is enough to validate pipeline behavior without large downloads.
Future adapters should add DataTrove/FineWeb2 and Hugging Face streaming
without changing the blend JSON contract.

Implemented source availability inputs:

- `local_jsonl` with explicit `files`
- `local_jsonl`-compatible sources with `file_globs`
- manual `manual_availability` / `availability_rows`
- CSV/TSV/JSON `availability_file` with configurable language/document/token
  columns

Implemented blend controls:

- document-count target budgets
- equal-document language allocation
- alpha-smoothed language allocation
- availability-proportional language allocation
- explicit language weights
- source-weight allocation inside each language
- optional max upsampling factor
- `report_only`, `exact_text`, and `normalized_text` dedup modes

Implemented fixture profiles:

- `bridge_corpus_blend_fixture_local`
- `bridge_corpus_blend_multilingual_fixture_local`
- `bridge_corpus_blend_balanced_fixture_local`
- `bridge_corpus_blend_low_resource_fixture_local`
- `bridge_corpus_blend_domain_fixture_local`
- `bridge_corpus_blend_train_fixture_local`

The first five profiles use tiny 32-document releases for fast sampling-policy
checks. `bridge_corpus_blend_train_fixture_local` upsamples the same fixture
sources to a larger release so Bridge dataset construction has enough sequences
for a trainer smoke.

Run a sample-only fixture check:

```bash
PYTHONPATH=src:. python3 -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_corpus_blend_fixture_local \
  --start-at sample \
  --stop-after sample \
  --force-stage sample
```

Run sample through tokenization/audit:

```bash
PYTHONPATH=src:. python3 -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_corpus_blend_fixture_local \
  --start-at sample \
  --stop-after audit \
  --force-stage sample \
  --force-stage tokenize \
  --force-stage audit
```
