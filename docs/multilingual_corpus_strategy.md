# Multilingual corpus: study scope and reproduction

## Scope

The completed study uses FineWeb for English and FineWeb2 for the other
languages. It does not include an additional HQ/STEM corpus, a quality-based
curriculum, or a separate high-quality data arm. Earlier plans for these
extensions were not implemented in the reported experiments.

This document describes the corpus contract to preserve during repository
cleanup. The [Stage 1 dataset and validation card](stage1_dataset_validation_card.md)
and [Stage 2 experimental design](stage2_final_experimental_design.md) provide
stage-specific details. Configuration proposals are not evidence of data
actually consumed by a training run.

## Stage 1

The final grid uses nested K1, K12, K50, and K200 language sets, a shared 64k
SentencePiece Unigram tokenizer, and language sampling with exponent 0.3.
The study definitions are in
`configs/scaling_law/multilingual_moe_ab_v2/study_spec.json` and its production
overlays; the language sets are in
`configs/language_groupings/thesis_fw2_v2_k*.json`.

Preserve document-level sampling manifests, the training/validation split,
and the tokenizer's training-only inputs. Realized target-language exposure
is reconstructed from training-mixture indices; total tokens divided by
language count is not an adequate substitute for this nonuniform sampler.
The release evidence is recorded under
`result_analysis/stage1_abcd_jointmoe_x1_v1/`.

K16 was a predecessor corpus tier, not a tier in the final paper grid.
Retiring its launch profiles does not remove the need to retain K16-to-K12
migration records and validation logic used to establish corpus lineage.

## Stage 2

Qwen, Nemotron, and DeepSeek use the retained K200 corpus with family-specific
trained tokenizers. Preserve each family's document manifest, tokenizer,
tokenized-data manifest, and checkpoint exposure accounting. Equal native
token budgets do not imply identical text exposure across tokenizers.

The original-data baseline has a separate data history. Do not describe it
as a perfectly matched data control for the other families; consult the
Stage 2 design and source manifests for the comparison boundaries.
Native tokenizer preparation is configured under `configs/stage2/tokenization/`.
The historical `configs/language_groupings/200_languages_grouping.json` is
also referenced by baseline production and pinned cooldown provenance;
it must not be replaced with a different inventory under the same path.

## Preservation rules

- Keep exact source revisions, language memberships, sampling seeds, split
  assignments, tokenizer hashes, and per-language manifests with each release.
  `configs/data_sources/fineweb2_v2_1_1_source_lock.json` records a source lock;
  use the release-specific evidence when reconstructing a particular run.
- Keep training and validation documents separate and exclude validation data
  from tokenizer fitting. Preserve the corresponding audit records.
- Keep sampled documents, tokenized data, checkpoints, and result artifacts
  unchanged during code cleanup. Do not regenerate historical evidence merely
  to update paths or naming.
- Upstream filtering and deduplication do not establish a separate local
  benchmark-contamination, privacy, or toxicity audit. Report only checks
  supported by the released evidence.
- Raw documents are not distributed in ordinary Git or the reviewer package.
  Follow upstream access and licensing terms for corpus reproduction.

## Reproduction paths

For inexpensive reproduction of reported findings, follow
[paper reproduction](paper_reproduction.md), using the released observations
and fitted artifacts. Retraining requires the original corpus and tokenizer
manifests, stage-specific preparation configurations, and training recipes;
see [onboarding](onboarding.md) and the Stage 2 design linked above.

Unused HQ planning tools and configurations can be retired together with
their callers and dedicated tests. Their removal must not alter FineWeb
sampling, split construction, exposure reconstruction, or existing artifacts.
