# Language-composition side study: decision record

Status: **selection design implemented and independently verified; dataset
sampling and training have not been launched.**

This note records why the Stage 1 language-composition side study uses the
ATLAS-50 candidate frame, how the two new K=12 arms are constructed, which
language-distance information is used, and the resulting claim boundary. The
machine-readable authority is
[`language_composition_selection_v1.json`](../configs/scaling_law/multilingual_moe_ab_v2/language_composition_selection_v1.json).
The generated audit is
[`selection_report.md`](../result_analysis/language_composition_selection_v1/selection_report.md).

## Research question and estimand

The side study asks:

> How does changing the K=12 language composition affect the E1/E16/E32
> comparison at approximately 190M active parameters under the frozen Stage 1
> training pipeline?

The intended estimand is the **pipeline-conditional effect** of replacing the
language set while holding the FineWeb/FineWeb2 source policy, official
rehydration, alpha-0.3 sampler, tokenizer, architecture, token budget, and
training recipe fixed.

It is not the pure causal effect of linguistic structure independent of corpus
quality, topics, tokenizer fertility, or data availability.

## Why ATLAS-50 is the candidate frame

The existing ATLAS-aligned K=12 reference is contained in the ATLAS-50 set.
ATLAS-50 is therefore the smallest externally motivated candidate universe in
which composition can be changed without also changing to a new corpus
inventory or an independently curated language pool.

This choice provides:

- direct interpretability relative to the current ATLAS K=12 experiment;
- complete, pinned FineWeb/FineWeb2 availability data for resource matching;
- complete ISO, script, Glottocode, URIEL+, and Glottolog mappings;
- continuity with the current tokenizer and corpus pipeline; and
- a bounded frame on which exact subset optimization is practical and
  reproducible.

ATLAS itself chose its 50 languages to span language families, scripts, and
resource levels from the FLORES-200/MADLAD-400 intersection. See
[ATLAS](https://arxiv.org/abs/2510.22037v2) and its local source under
`external/research/master_thesis/.reference-paper-sources/atlas-2510.22037/`.

The limitation is explicit: results are conditional on ATLAS-50. They do not
establish that the same compact/diverse effect holds for subsets drawn from
K=200 or all languages. A K=200-anchored selection would be a valuable
external-validity follow-up, but it would also introduce a wider distribution
of corpus availability and quality.

## Study arms

The study has three K=12 arms:

1. **Reference:** the existing ATLAS-aligned K=12 composition.
2. **Compact:** a resource-feasible set with low within-set distance on every
   primary axis.
3. **Diverse:** a resource-feasible set with high within-set distance on every
   primary axis.

The two promoted groupings are:

- [`thesis_fw2_v2_k012_compact.json`](../configs/language_groupings/thesis_fw2_v2_k012_compact.json):
  `cat_Latn, deu_Latn, eng_Latn, spa_Latn, fra_Latn, ita_Latn, jpn_Jpan,
  nld_Latn, por_Latn, ron_Latn, rus_Cyrl, cmn_Hani`.
- [`thesis_fw2_v2_k012_diverse.json`](../configs/language_groupings/thesis_fw2_v2_k012_diverse.json):
  `arb_Arab, eng_Latn, spa_Latn, fra_Latn, jpn_Jpan, kor_Hang, nld_Latn,
  pol_Latn, rus_Cyrl, tha_Thai, vie_Latn, cmn_Hani`.

The arms are not forced to be disjoint. Requiring artificial non-overlap would
replace the distance objective with an additional researcher-chosen constraint
and could yield less representative sets.

## Hard selection constraints

Every candidate arm must:

- contain exactly 12 languages from the frozen ATLAS-50 frame;
- contain `eng_Latn`;
- use the existing alpha-0.3 language-sampling policy;
- remain close to the reference English sampling probability;
- remain close to the reference effective language count; and
- avoid additional finite-corpus cycling under the target exposure budget.

These constraints prevent the compact/diverse contrast from simply becoming
an English-share, mixture-imbalance, or corpus-repetition contrast. They do not
control corpus quality or topic composition perfectly; those remain part of
the pipeline-conditional treatment and must be reported diagnostically.

## Language-distance provenance

The implementation does not call the original `lang2vec` package or the
`urielplus` Python package at runtime. It consumes hash-pinned artifacts from
the published
[Modality Matching Matters repository](https://github.com/Swithord/urielplus-modality-matters)
at commit `27552ef0ff057cb94e72b8fc059179029c69ca50`, together with
Glottolog 5.2.1.

The typological matrix originates from
[URIEL+](https://github.com/LeeLanguageLab/URIELPlus). URIEL+ improves the
coverage, configurability, imputation, and distance calculation of original
URIEL/`lang2vec`. The follow-up modality-matching work then supplies
representations suited to the structure of each modality.

The original [`lang2vec`](https://github.com/antonisa/lang2vec) remains a
reasonable external sensitivity source, but it is not the primary authority:
its precomputed distances use the older URIEL data and more generic vector
distance construction.

## Primary axes

The compact/diverse arms are selected jointly along three separately reported
axes. They are not collapsed into a researcher-weighted scalar.

### Typology

The released URIEL+ dataset contains 800 binary structural features covering
areas such as syntax and word order, morphology, phonology, and phoneme
inventory. Missing values are filled in the released union/SoftImpute matrix.
The modality-matching method organizes these features into 325 latent islands.
Each language is represented by its posterior probability for every island,
and pairwise typological distance is cosine distance between those posterior
vectors.

Typology is therefore already a broad composed measure of **observed language
structure**. It does not include genealogy, geography, the script instantiated
in the training corpus, corpus quality, or tokenizer behavior.

### Phylogeny/genealogy

The primary genealogical distance is normalized hyperbolic distance between
released embeddings learned from the Glottolog family tree. Hyperbolic space
is used because it is appropriate for hierarchical tree structure.

Genealogy is retained separately from typology because historically related
languages can diverge structurally, and unrelated languages can converge
through contact. It is not treated as an independent causal effect; the three
axes jointly construct the composition intervention.

### Script/orthography

Script distance is `0` when two training language IDs use the same script and
`1` otherwise. The script comes from the exact FineWeb language-script suffix,
not from the general URIEL+ scriptural vector.

This choice reflects the orthography actually presented to the tokenizer and
model. It is intentionally coarse: Latin-versus-Cyrillic and Latin-versus-Han
both receive distance 1. The paper should call this an **orthographic
condition**, not a finely graded linguistic distance.

### Geography

URIEL+ and the modality-matching code also provide geographic distance. The
current primary selection omits it. Geographic proximity captures meaningful
areal/contact relationships, but it can also proxy migration, culture, corpus
source, topic, and resource conditions. Including it as an equally weighted
intrinsic language property would weaken interpretation of the intended
structural-and-orthographic contrast.

Geography may be added as a post-selection sensitivity or descriptive
diagnostic. It must not be silently promoted to a primary objective after
training outcomes are known.

## Why not use one universal composite or every API output?

URIEL+ exposes typological, phylogenetic, geographic, and scriptural vector
families, along with multiple distance metrics, aggregation methods,
imputation strategies, sources, and custom feature subsets. There is no single
universally accepted setting that represents complete language distance.

Using every output would not remove researcher discretion. It would introduce
decisions about redundancy, missing coverage, normalization, and weighting,
and could count correlated properties several times.

Two defensible designs are possible:

- a single-axis study of **URIEL+-defined typological diversity**; or
- the current broader, preregistered composition intervention using typology,
  genealogy, and actual training script as separate axes.

The current design chooses the second because the research risk concerns
multilingual pretraining composition, for which historical relatedness and the
orthography seen by the tokenizer are plausible mechanisms. The claim is
diversity on these three predefined axes, not complete language diversity.

## Distance aggregation and exact selection

For a K=12 set, each axis is summarized as the mean distance across all
`12 choose 2 = 66` unordered language pairs. No language pair is singled out
or weighted more heavily.

For each axis, the exact resource-feasible minimum and maximum are solved
first. Raw distances are then normalized to the feasible 0--1 range. These are
feasible-range scores, not statistical z-scores.

The compact objective lexicographically minimizes the normalized axes from
the largest current axis downward; the diverse objective analogously
maximizes the smallest current axis. This constructs balanced extremes rather
than allowing exceptional separation on one dimension to compensate for no
separation on another. Deterministic tie-breaking freezes a unique result.

The exact mixed-integer workflow completed 282 solves. Every solve reported
optimal status and zero MIP gap. The final gates require:

- `compact < reference < diverse` on every primary axis;
- compact at or below the lower feasible tertile on every primary axis;
- diverse at or above the upper feasible tertile on every primary axis;
- the same direction under secondary typology and genealogy measures;
- complete pairwise coverage and resource feasibility; and
- zero-gap optimality.

## Secondary measures and sensitivity analysis

The primary arms are checked, but not selected, using:

- the official four-decimal URIEL+ angular distance over the released
  800-feature row; and
- a direct DistaLs-style Glottolog tree distance.

The full selection is also rerun after excluding Persian to test sensitivity
to the documented `fas_Arab`/Western Farsi mapping. Both compact and diverse
memberships are unchanged under that rerun.

All 20 preregistered gates pass. The sealed receipt is
[`selection_manifest.json`](../result_analysis/language_composition_selection_v1/selection_manifest.json).

## Metric disposition and remaining diagnostics

| Information | Role | Rationale |
| --- | --- | --- |
| Syntax, morphology, phonology, inventory | Included within URIEL+ typology | Aggregate structural construct; avoid independently reweighting hundreds of correlated features. |
| Alternative typology and genealogy measures | Secondary validation | Test representation dependence without double-counting the same construct in selection. |
| Coarse family labels | Represented through genealogy | A separate family-count objective would duplicate genealogical information. |
| Geography/contact | Proposed sensitivity/diagnostic | Meaningful but entangled with sociocultural and corpus factors. |
| Lexical similarity or vocabulary overlap | Proposed sensitivity/diagnostic | Relevant to transfer but entangled with script, tokenizer, and observed corpus. |
| Tokenizer fertility and subword overlap | Pre-training diagnostic mediator | Potential mechanism of the total pipeline effect, not an intrinsic language-distance definition. |
| Corpus size, quality, topics, and repetition | Constraint/audit variables | Data properties rather than linguistic distance; match or report them explicitly. |
| Learned model-representation similarity | Excluded from selection | Depends on an already trained model and would make a from-scratch selection model-dependent or circular. |

Before dataset sampling or training, the smallest useful additional package is
to freeze and report:

1. correlations among typology, genealogy, and script over all ATLAS-50 pairs;
2. geography and lexical/vocabulary-overlap values as non-decision
   sensitivities where coverage is adequate; and
3. corpus/domain, tokenizer-fertility, and realized exposure diagnostics for
   all three arms.

These items are recommendations, not evidence already produced by the sealed
v1 selector.

## Relevant literature

- [ATLAS: Towards Data and Model Scaling Laws for Multilingual Language Models](https://arxiv.org/abs/2510.22037v2)
  motivates the reference language frame and multilingual exposure/repetition
  analysis.
- [URIEL and lang2vec](https://aclanthology.org/E17-2002/) introduces the
  original typological, geographic, and phylogenetic vector resource and query
  interface.
- [URIEL+](https://aclanthology.org/2025.coling-main.463/) expands typological
  coverage and provides configurable aggregation, imputation, confidence, and
  distance calculation.
- [Modality Matching Matters](https://aclanthology.org/2026.eacl-srw.8/)
  motivates speaker-distribution geography, hyperbolic genealogy, and latent
  typology rather than one representation for every modality.
- [DistaLs](https://aclanthology.org/2025.emnlp-demos.23/) documents the
  multiplicity, redundancy, and task dependence of language-distance measures
  and supplies the secondary Glottolog-tree construction.
- [When Is Multilinguality a Curse?](https://aclanthology.org/2024.emnlp-main.236/)
  directly studies how data quantity, linguistic similarity, vocabulary
  overlap, and model capacity alter multilingual language-model outcomes.
- [Match the Script, Adapt if Multilingual](https://aclanthology.org/2022.acl-long.106/)
  studies pretraining-language diversity, relatedness, and script in
  cross-lingual transfer.
- [LangSAMP](https://aclanthology.org/2025.acl-long.88/) provides evidence that
  language and script encode distinct information relevant to multilingual
  representations and source-language selection.
- [Unknown Script](https://aclanthology.org/2024.naacl-srw.14/) shows that
  tokenizer choice can be more influential than shared script, motivating
  tokenizer diagnostics and a bounded script claim.

## Reproducibility boundary

All repository authorities, external artifact SHA-256 values, implementation
source hashes, environment versions, pairwise distances, solver traces,
promoted groupings, and selection gates are recorded under
[`result_analysis/language_composition_selection_v1/`](../result_analysis/language_composition_selection_v1/).

The selection identity is
`3aeab19d5f39de1967e5d2b47285232dd431bad532f73f610ba629739bff41a9`.
Re-running the independent verifier reproduced all seven generated artifacts
byte for byte.
