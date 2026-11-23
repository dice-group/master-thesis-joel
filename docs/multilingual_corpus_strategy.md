# Training corpus

The study trains on FineWeb (English) and FineWeb2 (all other languages). It uses no additional
high-quality or STEM data and no quality-based curriculum.

## Stage 1

- Nested language sets with 1, 12, 50 and 200 languages
  (`configs/language_groupings/thesis_fw2_v2_k*.json`).
- One shared SentencePiece Unigram tokenizer with 64,000 tokens, trained on the training split only.
- Document-level sampling with probabilities proportional to the language's data raised to
  τ = 0.3, seed 42. The train/validation split is made before tokenizer training.
- Study definition: `configs/scaling_law/multilingual_moe_ab_v2/study_spec.json` and its
  production overlays.

Because the sampler is not uniform, the training tokens of each language are reconstructed from
the training mixture indices, not computed as total tokens divided by the number of languages.

## Stage 2

Qwen, Nemotron and DeepSeek use the same 200-language corpus with their own trained tokenizers
(`configs/stage2/tokenization/`). Equal token budgets therefore do not mean equal amounts of text.
The baseline keeps the Stage 1 tokenizer and data.

## What is kept with each run

- Source revisions (`configs/data_sources/fineweb2_v2_1_1_source_lock.json`), language sets,
  sampling seeds, the train/validation split, tokenizer hashes and per-language manifests.
- Training and validation documents stay disjoint, and validation data is never used for the
  tokenizer.
- Filtering and deduplication are those of FineWeb2. The study adds no separate contamination,
  privacy or toxicity audit.
- Raw documents are not distributed. Their use follows the FineWeb and FineWeb2 terms.

See the [Stage 1 dataset card](stage1_dataset_validation_card.md) and the
[Stage 2 design](stage2_final_experimental_design.md) for details.
