# Stage 1 dataset and validation card

## Scope and authority

Stage 1 uses the FineWeb2-based, 200-language corpus release referenced by the
frozen A/B-v2 study contract. The sealed release tables and manifests are the
authority for realized documents, tokens, language membership, and hashes;
configuration values describe the intended policy and are not substitutes for
observed release records.

## Construction contract

- Sampling is at document level with seed 42 and language probabilities
  proportional to available language mass raised to `alpha = 0.3`.
- The validation split is assigned before tokenizer and training sampling.
- Tokenizer training is restricted to the training split.
- Actual optimizer-step token horizons and realized per-language exposure are
  authoritative for analysis; nominal equal-share `D/K` values are not.
- K1, K12, K50, and K200 are fixed nested study cohorts. K1 validation covers
  all 200 languages, while K12/K50/K200 validation covers only their trained
  cohort. Cross-tier zero-shot comparisons therefore are not available.

The frozen policy is defined by
`configs/scaling_law/multilingual_moe_ab_v2/study_spec.json` and its registered
JointMoE-x1 overlay. Release-level evidence is documented under
`result_analysis/stage1_abcd_jointmoe_x1_v1/`.

## Independence and reuse boundaries

- Training and validation documents are required to be disjoint by the frozen
  split contract; tokenizer fitting must not consume validation documents.
- Languages and checkpoint readouts are nested observations. They are not
  independent training replicates.
- The primary A-D grid has one configured training seed per trajectory. The
  separate B-ladder seed panel is bounded robustness evidence and is not pooled
  into the 64-trajectory fit.
- Inventory counts and censoring status are release-specific. Use the inventory
  version bound to each fit; censored corpus counts must not be treated as exact
  unique-token counts.

## Filtering, deduplication, and contamination

The upstream FineWeb2 release reports language-adaptive filtering and
deduplication; this local study does not independently re-prove those upstream
operations. The Stage 1 artifact must preserve the exact source lock and
release manifests used to select documents. The current publication artifact
does **not** establish a separate local, benchmark-specific contamination
exclusion audit, so the paper must not claim benchmark decontamination beyond
what an explicitly released manifest proves.

No unfavorable trajectory, failed attempt, duplicate evaluation candidate, or
recovery copy may be removed based on its outcome. The release distinguishes
canonical evaluation artifacts from recovery copies so they are not counted as
replicates.

## Access and licensing

Raw corpus documents and checkpoints are not distributed through ordinary Git
or the reviewer bundle. Access must follow the upstream source and
institutional terms. Before public artifact release, provide source/version
identifiers, access instructions, a use-rights review, and an explicit license
statement for every distributed derived artifact. Repository access itself is
not a license grant.

## Claims supported and not supported

The release supports conditional comparisons of multilingual validation loss
within the fixed decoder, tokenizer, corpus policy, sampler, routing, and
training recipe. It does not by itself establish universal language sampling,
downstream capability, fully seed-general architecture effects, universal
repetition laws, or benchmark decontamination.
