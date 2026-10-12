# Multilingual data sources

The scaling-law study uses FineWeb for English and FineWeb2 for the other
languages. See the [corpus strategy](multilingual_corpus_strategy.md) and
[dataset and validation card](stage1_dataset_validation_card.md) for the
sampling, tokenizer and validation contracts.

`configs/data_sources/source_inventory.json` also contains fixture inputs and
historical candidate sources. Candidate entries are not evidence that a source
was consumed by the paper's training runs; use the run-specific manifests.
