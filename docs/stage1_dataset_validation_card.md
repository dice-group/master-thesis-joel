# Stage 1 dataset card

## Construction

- Corpus: FineWeb2 (FineWeb for English), 200 languages, defined by
  `configs/scaling_law/multilingual_moe_ab_v2/study_spec.json`.
- Sampling at document level, seed 42, with language probabilities proportional to the available
  data raised to τ = 0.3.
- The validation split is assigned before tokenizer training and training sampling. The
  tokenizer sees training documents only.
- Analyses use the realized training tokens of each language, not the nominal equal share D/K.
- The language sets with 1, 12, 50 and 200 languages are nested. Validation covers the trained
  languages of each set; the 1-language models are also validated on all 200 languages.

## Units of analysis

- Languages and endpoints of the same run are repeated measurements, not independent runs.
- The main grid has one seed per configuration. The three-seed panel at 190M active parameters
  is a separate robustness check and is not pooled into the fits.
- Exact unique-token counts are known for 74 languages. For the other 126 they are lower bounds.

## Filtering and contamination

Filtering and deduplication come from FineWeb2 and were not repeated here. No separate
benchmark-contamination check was done, so no decontamination is claimed. No run, failed attempt
or evaluation was excluded based on its outcome.

## Access

Raw documents and checkpoints are not distributed in Git. Use of the corpus follows the FineWeb
and FineWeb2 terms.

## Scope of the results

The data supports comparisons of per-language validation loss within the fixed architecture,
tokenizer, corpus, sampler, routing and training recipe. On its own it does not establish
downstream capability, effects that hold across seeds in general, or benchmark decontamination.
