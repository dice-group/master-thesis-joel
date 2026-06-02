# Dataset Construction Plan

## Core Decision

Do not start by crawling and cleaning the web ourselves. Also do not blindly
concatenate existing corpora.

The practical SOTA-aligned path is:

1. Reuse proven curated corpora and proven curation tools.
2. Normalize all candidate sources into one manifest schema.
3. Run source-local audits, language checks, and license/access checks.
4. Deduplicate and decontaminate at the selected-corpus level.
5. Build multiple mixture variants.
6. Train small proxy models and promote only the best mixtures.

Raw Common Crawl curation should be a later path, and only through proven
frameworks such as DataTrove or NeMo Curator.

## What Current Research Suggests

The strongest recent data work converges on several points:

- FineWeb2 shows that multilingual data curation needs per-language adaptation,
  filtering, deduplication, and dedup/quality-aware rebalancing, not one global
  heuristic.
- DataComp-LM/DCLM shows that data selection should be evaluated through
  standardized small-to-medium model training and downstream evals, not only
  offline quality scores.
- Nemotron-CC shows a strong raw-web pipeline order: extract and clean,
  deduplicate, quality classify, then generate synthetic data only from the
  highest-quality subset.
- Dolma shows the value of transparent source mixtures, detailed documentation,
  and reproducible curation tooling.
- Qwen3 and Nemotron pretraining recipes show that final quality comes from
  staged mixtures: broad foundation data first, then higher-quality reasoning,
  STEM, code, and long-context phases.

Therefore, our first implementation should be a meta-curation and mixture
system over strong existing sources. We should add custom raw-web curation only
when existing sources cannot cover a language, domain, or quality target.

## Source Handling Policy

### Use Existing Curated Corpora First

For FineWeb2, CulturaX, MADLAD-400, HPLT, GlotCC, Glot500/Glot2000, DCAD-2000,
Nemotron datasets, The Stack v2, FineMath, OpenWebMath, Dolma, and DCLM-style
sources:

- Do not rerun their full extraction pipeline by default.
- Do not assume their quality labels are comparable across sources.
- Keep their original metadata and quality scores.
- Convert their metadata into a shared source manifest.
- Run our own language-script sanity checks on samples.
- Run cross-source deduplication over selected candidate shards.
- Run benchmark contamination checks over selected candidate shards.
- Record license and access constraints before a source can enter a release.

### Curate Raw Web Only When Needed

If a target language or domain is not adequately covered by existing corpora,
curate raw web with a proven toolchain:

```text
Common Crawl / web source
-> extraction and Unicode cleanup
-> language/script identification
-> exact deduplication
-> fuzzy/MinHash deduplication
-> substring deduplication where feasible
-> language-adaptive quality filtering
-> domain/source classification
-> safety/PII filters
-> optional synthetic transformation from highest-quality documents
-> source manifest
```

Prefer DataTrove for FineWeb/FineWeb2-style multilingual processing and NeMo
Curator for Nemotron-style English/general/code/math curation. Avoid ad-hoc
HTML extraction, ad-hoc language ID thresholds, and one-off cleaning scripts.

## Pipeline Order For This Repo

### Phase 0: Manifest Schema

Implement a source and release manifest before building larger datasets.

Each source entry should include:

- source name, version, URL, access requirements, license
- source type: web, reference, code, math, STEM, synthetic, parallel,
  post-training
- language ID scheme and mapping to canonical `xxx_Script`
- document count, token count, byte size where known
- quality score fields and their definitions
- dedup status: exact, fuzzy, cross-source unknown/known
- contamination status
- intended training stage
- allowed use: train, eval, ablation, rejected

Each release manifest should include:

- release ID, e.g. `corpus_200_proxy_capability_anchor_v1`
- language tier
- source weights and domain weights
- per-language target docs/tokens
- sampling seed and split seed
- up/downsampling extremes
- selected shard paths
- tokenized Megatron prefixes
- audit and contamination reports

### Phase 1: Source Inventory And Availability

Build adapters that can inspect candidate sources without downloading the full
corpus where possible.

Outputs:

- `source_inventory.json`
- per-source language availability CSV
- per-source domain availability CSV
- small sample packs for manual inspection

The first sources to wire:

1. FineWeb2
2. Nemotron released data that passes access/license checks
3. The Stack v2
4. Nemotron-CC-Math / FineMath / OpenWebMath
5. MADLAD-400 and GlotCC as coverage probes
6. CulturaX and HPLT as quality/cross-check pools

### Phase 2: Candidate Pool Construction

For each dataset family, produce a candidate pool larger than the final proxy
budget. Apply cheap filters first and expensive checks later.

Recommended order:

1. source access and license gate
2. source-local metadata filtering
3. language/script mapping
4. domain/source balancing
5. candidate sampling
6. cross-source exact deduplication
7. cross-source fuzzy deduplication where budget allows
8. contamination checks
9. final sampling
10. manifest freeze

For very large sources, do candidate sampling before expensive cross-source
deduplication, then deduplicate the candidate pool. For final scale runs, run
cross-source deduplication on the full selected release, not only on tiny
samples.

### Phase 3: Dataset Variants

Construct at least these proxy variants:

- `corpus_200_proxy_capability_anchor_v1`
- `corpus_200_proxy_multilingual_heavy_v1`
- `corpus_200_proxy_balanced_frontier_v1`
- `corpus_200_proxy_low_resource_boosted_v1`
- `corpus_200_proxy_domain_heavy_reasoning_v1`

All variants should use:

- same tokenizer policy inside a data-mixture comparison
- same train/validation split policy
- same training token budget
- same model architecture
- same evaluation suite
- same reporting workbook/CSV shape

Only the data mixture should change unless the experiment explicitly says
otherwise.

### Phase 4: Tokenizer Training, Tokenization, And Audit

For each release:

1. sample documents at document level
2. write stable per-source/per-language JSONL shards
3. train the configured tokenizer family on the sampled training documents
   from scratch using an explicit tokenizer recipe. The initial
   architecture-faithful comparison uses 64k vocabularies for every tokenizer
   family.
4. write `tokenizer_manifest.json`
5. convert to Megatron GPT `bin/idx` once per tokenizer, forwarding
   tokenizer-specific settings such as `trust_remote_code`
6. write per-tokenizer `megatron_data_manifest.json` files and the aggregate
   `tokenized_manifests.json`
7. audit:
   - prefix files exist
   - per-language document counts
   - per-language token counts
   - tokenizer path and vocabulary size lineage
   - source/domain percentages
   - up/downsampling extremes
   - duplicated document estimates
   - contamination checks

The training stage must consume only frozen release manifests.

Do not use instruction-model tokenizer directories as the default tokenizer
source for from-scratch pretraining. Existing Hugging Face tokenizers may be
used only for explicit compatibility smokes or controlled ablations.

### Phase 5: Proxy Training And Promotion

Train small proxy models before scaling.

Suggested ladder:

- 4-12 language smoke, tiny model, short run
- 200-language proxy, small model, fixed token budget
- 500+ language proxy, small model, fixed token budget
- scale candidate, larger model and longer budget

Promotion gates:

- multilingual evals improve or remain competitive
- English/general benchmarks do not collapse
- math/code are competitive for model scale
- low-resource-language quality samples are acceptable
- contamination and PII reports are clean enough for the release
- tokenization and Bridge training artifacts are reproducible

## What To Implement First

1. `configs/data_sources/source_inventory.json`
   - static source registry with URLs, licenses, roles, and access status.

2. `configs/corpus_blends/*.json`
   - one JSON per candidate mixture family.

3. `multilingual_megatron.pipeline.stages.sampling.tools.build_source_availability`
   - produces per-source/per-language availability reports.

4. `multilingual_megatron.pipeline.stages.sampling.tools.build_corpus_manifest`
   - turns a blend JSON plus availability reports into a frozen release
     manifest.

5. `multilingual_megatron.pipeline.stages.sampling.tools.sample_corpus_release`
   - samples documents into release shards from the manifest.

6. `multilingual_megatron.pipeline.stages.sampling.tools.audit_corpus_release`
   - checks source/domain/language/token counts, upsampling, dedup signals, and
     contamination report presence.

7. Pipeline profile family:
   - `bridge_corpus_200_proxy_capability_anchor`
   - `bridge_corpus_200_proxy_multilingual_heavy`
   - `bridge_corpus_200_proxy_balanced_frontier`

Start with manifest and reporting code before large downloads. The first useful
deliverable is not a huge dataset; it is a reproducible source inventory plus
candidate blend manifests that tell us exactly what would be sampled.

## Decision Boundary

Use existing corpora when they satisfy:

- license/access is acceptable
- language IDs are usable or mappable
- source quality is documented
- enough metadata exists for audits
- dedup/contamination can be layered on top

Curate ourselves only when:

- a target language is missing or badly underrepresented
- a key domain is missing
- the available corpus is too noisy after sampling audit
- licensing or provenance blocks the better existing source

This keeps the study focused on the actual research question: which data
mixtures and pretraining recipes produce the best massively multilingual model,
not whether we can rebuild every upstream web-corpus pipeline from scratch.
