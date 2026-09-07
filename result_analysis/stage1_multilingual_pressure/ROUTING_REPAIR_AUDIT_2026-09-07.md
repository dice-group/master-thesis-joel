# Routing diagnostic audit and repair plan

Read-only investigation of existing analysis, collection code, checkpoints, and validation inputs. No training/evaluation jobs were launched and no manuscript or runtime code was changed.

## Confirmed status

- Current release: `result_analysis/stage1_abcd_jointmoe_x1_v1/tables/routing_layers.parquet`: 504,504 layer-language rows, 34,650 distinct readout-language streams, 300 sparse-model readouts.
- All 300 sparse checkpoint directories contain `.metadata` and nonempty `.distcp` shards. This is an availability check, not a successful checkpoint-load or checksum audit.
- The pinned tokenizer exists. All 200 validation prefixes under `splits.validation` in `outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3/corpus/tokenized/validation_megatron_data_manifest.json` have `.bin` and `.idx` files.
- Evaluation manifests/specs and language JSONs were inspected on a bounded panel spanning all four sizes. The source JSON stores per-expert aggregates and validation stream lengths, not token-level assignments or separate padded-expert counts.

## Root cause

`src/multilingual_megatron/pipeline/stages/final_loss/per_language_checkpoint_eval.py` pads the last sequence and adds all-padding samples to round the sample count to an evaluation batch multiple. Its dataset returns tokens, labels, positions, and a loss mask, but no separate routing-validity mask.

`external/Megatron-Bridge/src/megatron/bridge/training/gpt_step.py` passes input IDs, positions, attention mask, and labels to the normal model forward. It does not supply this stream's padding mask to the router.

`src/multilingual_megatron/pipeline/stages/final_loss/moe_validation_diagnostics.py` can filter a supplied padding mask, but treats every position as valid when it receives `None`. Consequently existing routing counts include padding. The loss mask independently excludes padding and special target tokens from NLL scoring; this routing audit does not establish a loss-scoring defect.

The diagnostic's internal count identities pass because both its numerator and expected-assignment denominator include padding. Existing `evidence_available` flags do not certify that padding was excluded.

## Quantified impact

Derived from released forwarded counts and the pinned validation manifest's exact real-token counts, with no missing language mappings:

| Active-size setting | Median padded fraction, all retained routing streams | Maximum |
|---|---:|---:|
| A | 0.268% | 40.801% |
| B | 0.355% | 23.887% |
| C | 0.106% | 11.202% |
| D | 0.106% | 11.202% |

The largest fraction is Bambara (`bam_Latn`), e.g. `prod_eval_a_e16_k001_d1000000000`: 589,824 forwarded positions versus 349,168 real tokens. Restricting the audit to the common 12 languages gives a maximum padded fraction of approximately 0.917%. Thus contamination is heterogeneous; it does not imply every routing curve changes substantially after repair. A contamination fraction alone is not a bound on normalized mutual-information error.

The complete audit records all 34,650 stream-level fractions in the local,
Git-ignored archive:
[`routing_padding_audit_20260907.csv`](outputs/routing_audit_20260907/routing_padding_audit_20260907.csv).
Its repository-relative path is
`result_analysis/stage1_multilingual_pressure/outputs/routing_audit_20260907/routing_padding_audit_20260907.csv`.
SHA-256: `6e61b8194d1028632bbef87afde9418563739964d7f19ee5dc53e2d4c5d13a3f`.
This generated CSV is preserved locally and is not included in a Git clone.
Fractions include real special-token positions as real rather than confusing
them with padding.

## What can be recovered

Existing aggregates quantify the contamination but do not identify which experts received padding. Subtracting the total padding count or renormalizing counts cannot recover the real-token distribution. With the retained checkpoints and validation data, corrected forward-only evaluation is feasible in principle; retraining is unnecessary. GPU load/forward verification remains to be done.

Replaying only affected suffix batches and subtracting their padded assignments could be explored, but requires identical contexts, batch layout, numerical execution, and routing-map parity. A full replay of a small declared panel is simpler to validate.

## Minimal repair

1. Add an explicit real-position mask to the evaluation dataset, derived from stream lengths. Do not infer padding from token ID zero or reuse the loss mask: real special tokens and shifted input/target positions require an explicit metric definition.
2. Carry the mask through the evaluation batch path to a diagnostic-only context matching router flattening order and rank-local partitioning. Filter observed final routing maps and logits without changing routing decisions, attention, or the checkpoint. No vendored Megatron-LM edit is needed.
3. Record real, padded, and scored-token counts separately; retain per-language/per-layer expert counts, block-level counts for uncertainty, cohort membership, checkpoint/input/code identities, and rank/sample identities. Version the corrected schema and write new outputs beside the originals.
4. Verify partial tails, all-padding samples, real special tokens, mask layout, and distributed deduplication/partitioning. Do not infer replica identity solely from equality of aggregate expert counts. For Top-1 dropless evaluation, require each layer's count sum to equal the declared number of real positions. Require unchanged scored-token counts and NLL within a declared numerical tolerance. Test invariance to appended padding and altered batch padding.
5. Pilot one E32 checkpoint on common-language and high-padding examples before evaluating a scientific panel.

## Suggested scientific panel and plots

Start with the 190M-active setting, E in {4,16,32}, K in {12,200}, at two common token horizons: 12 checkpoint readouts. Evaluate the same common-12 language streams with equal language weights. This supports a bounded descriptive E-by-coverage comparison; fixed total training tokens do not imply matched target exposure. Add K50 (six readouts) or another active size only for a defined question. E1 has no routed-expert specialization to measure.

The existing `routing_specialization.png` is diagnostic-only. Its generator takes a median over all readouts grouped only by expert count and relative-depth bin, mixing coverage, size, and duration. Current mutual information is computed with token-count language weights over each model's trained-language set; changing K changes the scored population. Dividing by log(E) also changes the normalization across expert counts.

Prefer:

- Per-language effective expert usage versus relative depth, with K12/K200 shown separately at fixed size/horizon.
- Language-expert dependence on a fixed language cohort with equal language weights, reporting raw mutual information alongside normalized values; optionally a block-label permutation reference.
- Within-checkpoint language-pair routing similarity, grouped by family/script, if a sufficiently broad declared cohort is evaluated. Expert indices cannot be aligned across independently trained models. Associations are not a causal explanation for the loss result.

Do not pool expert indices across layers, since those experts are distinct modules. Treat successive cooled endpoint branches as related measurements, not uninterrupted routing trajectories or independent seeds.

## Priority

Repair collection and run a bounded evaluation panel before choosing a routing claim. The strongest question is whether the same original languages change how they share experts when the training mixture broadens. Keep this as supporting analysis unless corrected data establish a clear additional result. Historical aggregate plots are not ready for submission unchanged.
