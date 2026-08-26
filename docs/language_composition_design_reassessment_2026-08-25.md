# Language-composition side study: frame and distance reassessment

Date: 2026-08-25

Status: **research recommendation complete; the K=200 selector has not yet been
implemented and no new corpus or training run has been launched.**

This note reassesses the two decisions that remained vulnerable in the first
K=50 design:

1. which language inventory should be the source frame for the two new K=12
   arms; and
2. which language-distance information should define “compact” and “diverse.”

It supersedes the frame and metric recommendation in
[`language_composition_selection_decisions.md`](language_composition_selection_decisions.md)
for the intended next version. It does not delete or rewrite the reproducible
K=50 v1 artifacts.

## Short answer

Use the frozen Stage-1 K=200 inventory as the **source frame**, while keeping
the existing ATLAS K=12 set as the **reference arm**.

Do not justify K=200 by saying it contains “all languages with enough
resources.” The current K=200 is ATLAS-50 plus the 150 remaining FineWeb2
language units with the most documents. Resource adequacy must instead be a
hard, set-level constraint under the actual alpha=0.3 sampler and maximum token
budget.

Do not use all URIEL+ distance labels. The current code has eight labels, but
five are overlapping views of the same typological vector family. The most
defensible treatment is:

- broad **structural typology**;
- **genealogy**; and
- the **script used in the training corpus**.

Keep these as separate axes and use a noncompensatory exact selection rule.
Report geography and other representations as prespecified sensitivities. The
claim then concerns **structural, genealogical, and orthographic diversity**,
not a universal scalar called “language diversity.”

## Decision status

| Decision | Recommendation | Status |
| --- | --- | --- |
| Source frame | exact frozen Stage-1 K=200 | approved |
| Reference arm | exact existing ATLAS K=12 | approved |
| K=200 rationale | broadest already audited, nested study corpus frame | approved |
| Resource rule | set-level feasibility at maximum D; no extra cycling | approved in principle; exact tolerances must be frozen |
| Primary constructs | structural typology, genealogy, corpus script | approved |
| Aggregation across constructs | no weighted scalar; lexicographic minimax/maximin | approved |
| Geography | preregistered sensitivity, not a primary axis | approved |
| URIEL+ version | immutable release/commit and artifact hashes | must be frozen |
| Eligible metric frame | disclose K=196 after four rule-based exclusions | recommended; hash must be frozen |
| Latent typology convention | paper formula primary; released-code result sensitivity | decided; implementation test required |
| Final K=12 memberships | recompute only after the protocol gates are encoded | not yet selected |

## 1. Why K=200 is the better source frame

### K=50 is already a selected diversity sample

ATLAS did not define its 50 languages as a neutral universe. It drew them from
the FLORES-200/MADLAD-400 intersection, sorted by character count, selected
every sixth language, and manually moved choices that were too typologically
similar to languages already selected. This is documented in the
[ATLAS paper](https://arxiv.org/abs/2510.22037) and its
[local TeX source](../external/research/master_thesis/.reference-paper-sources/atlas-2510.22037/src/sections/90-appendix-chapters/91-app-methods-general.tex).

That makes ATLAS-50 useful for reproducing ATLAS, but weak as the universe in
which to search for both extremes. In particular, the compact set would be a
compact subset of a frame deliberately spread across families, scripts, and
resource levels.

### K=200 is the parent study's broadest frozen corpus frame

The Stage-1 study already freezes nested K=12, K=50, and K=200 inventories in
[`study_spec.json`](../configs/scaling_law/multilingual_moe_ab_v2/study_spec.json).
The exact K=200 construction is recorded in
[`thesis_fw2_v2_k200.json`](../configs/language_groupings/thesis_fw2_v2_k200.json):

> exact ATLAS-50, followed by the 150 remaining FineWeb2 languages with the
> highest training-document counts.

Using it has three defensible advantages:

- it is the broadest already frozen and audited language inventory in the
  current research program;
- it preserves direct comparability because the ATLAS K=12 reference remains
  nested inside it; and
- it offers a much wider feasible search space without inventing an unrelated
  external language catalogue.

This follows the useful universe/frame/sample distinction in
[Ploeger et al.](https://aclanthology.org/2026.cl-1.7/): K=200 is the corpus
frame from which the experimental K=12 samples are drawn. It is still a
FineWeb/FineWeb2-conditioned frame, not a representative sample of all human
languages.

### The resource argument must be stated precisely

The correct wording is:

> We use the frozen, availability-ranked Stage-1 K=200 corpus frame, the
> broadest audited nested language inventory in the study. Candidate K=12
> mixtures must additionally satisfy the actual alpha=0.3, maximum-token-budget
> feasibility constraints without additional corpus cycling.

The following wording is false and must not be used:

> K=200 contains all languages with enough resources.

The K=200 cutoff of 9,003 documents is induced by requesting 150 additions; it
was not chosen independently as a training-sufficiency threshold. The
[availability audit](../external/research/master_thesis/docs/research_extraction/atlas50_fineweb2_k200_availability_audit.md)
also shows that Bambara and Ewe enter through the ATLAS anchor below 10,000
FineWeb2 documents. Published multilingual corpora use different availability
floors, but pages, documents, sentences, and post-tokenization usable tokens
are not interchangeable units.

Most importantly, sufficiency depends on the complete K=12 mixture. Under
alpha smoothing, a small corpus receives a different target share depending on
the other eleven corpora. The final gate must use the post-validation physical
token counts in the frozen
[`sampling_plan_32b.json`](../outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3/corpus/sampling_plan_32b.json),
not a document-count proxy.

### Source frame versus eligible frame

K=200 should be the source frame. The optimizer should operate on an eligible
frame obtained by rules frozen before looking at the resulting memberships:

1. exact and unambiguous language-to-metric mapping;
2. complete primary-axis coverage under the frozen missing-data policy;
3. English included and exactly K=12;
4. matched English sampling probability and effective language count; and
5. no additional cycling at the largest study token budget.

The current metric join resolves 196 of 200 language units without inventing a
mapping or distance. The four exceptions are Western Armenian (`hyw_Armn`),
Esperanto (`epo_Latn`), Ido (`ido_Latn`), and the Sardinian macrocode
(`srd_Latn`). The recommended v2 rule is therefore to disclose a K=196
eligible frame that excludes exactly these four units for incomplete or
ambiguous primary-axis mapping. Inventing genealogy or silently choosing a
Sardinian variety would be less defensible. The exact K=196 order and hash must
be frozen before optimization.

K=200 also contains historical, dialectal, and constructed corpus units. The
recommended scope is operational: retain every K=200 unit that passes the same
mapping, coverage, and resource rules, because the estimand concerns the parent
study's actual corpus frame. Do not remove unusual languages after seeing that
the optimizer selected them. If the intended universe is instead only living
natural languages, define and freeze an external Glottolog-based status rule
before computing any distances; that would be a different eligible frame and
must be reported as such.

## 2. What URIEL+ actually provides

The apparent “six distances versus four vector families” discrepancy is a
version issue.

- Original [URIEL/lang2vec](https://aclanthology.org/E17-2002/) and the 2025
  [URIEL+ paper](https://aclanthology.org/2025.coling-main.463/) present six
  familiar distance labels: genetic, geographic, featural, syntactic,
  phonological, and inventory.
- The [current URIEL+ repository](https://github.com/LeeLanguageLab/URIELPlus)
  loads four vector families—phylogeny, typological, geography, and
  scriptural—and currently accepts eight labels after adding morphological and
  scriptural distances.

These labels are related as follows:

| Distance label | Vector family | Independent information? |
| --- | --- | --- |
| genetic | phylogeny | yes, relative to the other families |
| geographic | geography | yes, relative to the other families |
| scriptural | scriptural | yes, but added after the 2025 paper |
| featural | typological | broad typology vector |
| syntactic | typological | subset of `featural` |
| morphological | typological | subset of `featural` |
| phonological | typological | subset of `featural` |
| inventory | typological | subset of `featural` |

Therefore, “use all eight” does not avoid a subjective choice. It silently
gives five votes to typology, one each to genealogy, geography, and script.
It also mixes measures with different coverage and imputation reliability.
[DistaLs](https://aclanthology.org/2025.emnlp-demos.23/) explicitly warns that
naive averaging of overlapping language distances creates unwanted implicit
weights and combines conflicting measures.

The released URIEL+ typology matrix contains 800 dimensions: 474 syntax, 133
morphology, 30 phonology, and 163 inventory. Its broad `featural` distance is
already composed, but not neutral across subdomains. URIEL+ reports roughly
87% missing cells before imputation, so raw coverage and confidence must remain
visible even when SoftImpute produces a complete row. The
[URIEL reproducibility study](https://aclanthology.org/2024.naacl-srw.25/)
shows why an available distance is not, by itself, evidence of observed
typological support.

## 3. Recommended primary axes

### Structural typology

Use one broad typological representation, not `featural` plus its four
subtypes.

The primary is the paper-faithful latent-island representation from
[Modality Matching Matters](https://aclanthology.org/2026.eacl-srw.8/), derived
from the URIEL+ Union+SoftImpute matrix. It groups correlated/noisy raw features
instead of allowing every raw dimension to vote independently.

The exact representation for each island is the concatenated pair
`[P(z=0 | features), P(z=1 | features)]`; concatenate those pairs over all
islands and compute normalized angular distance. This follows the published
formula. The pinned released code instead returns only `P(z=1)` per island and
uses cosine distance. Preserve that released-code result as a sensitivity, not
as the primary definition. Before selection, unit-test the paper-faithful
reconstruction from the pinned island models and seal its pairwise matrix.

Use official URIEL+ broad-featural angular distance as a sensitivity. Report
syntax, morphology, phonology, and inventory separately as descriptive
decompositions, not as four additional primary votes. Also test alternative
imputation or raw-coverage restrictions so the extremes are not an artifact of
SoftImpute.

### Genealogy

Use the normalized hyperbolic Glottolog representation from
[Modality Matching Matters](https://aclanthology.org/2026.eacl-srw.8/). A
hierarchical embedding matches the structure of a family tree more naturally
than a generic flat cosine representation. Use a direct Glottolog tree/path
distance as the sensitivity.

Genealogy is not a substitute for typology. Historically related languages can
diverge structurally and unrelated languages can converge through contact;
[Ploeger et al.](https://aclanthology.org/2026.cl-1.7/) specifically caution
against using phylogeny as a proxy for typological diversity.

### Corpus script

Use same/different script from the exact FineWeb2 language-script identifier.
This measure is coarse, but it describes the writing system actually presented
to the frozen tokenizer. It also has complete coverage for the corpus frame.

This axis has unusually direct support in the parent context. ATLAS reports
significant transfer shifts for shared script and family, with the larger
effect for shared script. Controlled multilingual pretraining work also finds
script to be an important predictor of cross-lingual transfer
([Fujinuma et al.](https://aclanthology.org/2022.acl-long.106/)).

Use current URIEL+ scriptural distance only as a sensitivity. Script was future
work in the 2025 URIEL+ paper, the current vector was added later, its K=200
coverage is incomplete, and it need not match the script variant in the actual
FineWeb2 unit.

## 4. Why geography is a sensitivity rather than a primary axis

Geography contains real information about contact and areal effects. Omitting
it does lose that descriptive signal, so it must be reported rather than
ignored. It is nevertheless a weaker primary intervention axis here for three
reasons:

1. Geographic proximity can proxy migration, culture, topic, corpus source,
   and resource conditions rather than a property represented directly in the
   training text.
2. Its predictive value is task-dependent. In the closest large multilingual
   pretraining study, syntax explained 24.2% of the reported outcome variance;
   adding geography and lexical similarity increased this to 26.4%
   ([Chang et al.](https://aclanthology.org/2024.emnlp-main.236/)). This supports
   measuring geography, not giving it automatic equal status.
3. The preferred speaker-distribution geography from Modality Matching is not
   publicly reconstructible across K=200: the released artifact covers only a
   small high/medium-resource subset. Using a simple centroid merely to recover
   coverage would switch back to the representation that work was designed to
   improve.

The preregistered sensitivity should report geography for the selected arms
under a named, frozen representation wherever coverage is adequate. If future
work obtains a reproducible full-frame speaker geography, the entire selection
can be rerun with geography as a fourth separate axis; it must not be added
after observing training results.

## 5. Why not use a published single composite?

[Ng et al.](https://aclanthology.org/2026.eacl-srw.8/) publish an equal-weight
typology + genealogy + geography composite. This is the strongest candidate if
a single externally defined scalar is required. It is not the primary
recommendation because:

- it was evaluated for cross-lingual transfer-language ranking, not for
  constructing from-scratch pretraining mixtures;
- it excludes script, which has direct relevance in ATLAS;
- it improved most reported evaluation conditions but underperformed on some
  (notably Taxi1500), and the authors explicitly reject universal
  effectiveness; and
- its full geographic input cannot be reproduced over the present K=200 frame
  from the public artifact.

Likewise, [Chang et al.](https://aclanthology.org/2024.emnlp-main.236/) provide
useful direct-pretraining precedent for a syntax + geography + lexical
composite, but their design selects donors for one target language in much
smaller models. It is a valuable sensitivity, not an exact match to three
symmetric K=12 mixtures.

The literature does not supply a validated universal weight saying that one
unit of syntax equals one unit of genealogy, geography, or script. A separate,
noncompensatory axis design is therefore the more transparent scientific
choice.

## 6. Exact compact/diverse construction

For each primary axis `m` and K=12 set `S`, compute the mean over all
`12 choose 2 = 66` unordered language pairs:

```text
Q_m(S) = mean_{i<j; i,j in S} d_m(i,j)
```

Within the exact same feasible region, solve the minimum `L_m` and maximum
`U_m` for each axis and normalize:

```text
z_m(S) = (Q_m(S) - L_m) / (U_m - L_m)
```

Then use:

- **compact:** lexicographically minimize the normalized axes sorted from
  largest to smallest;
- **diverse:** lexicographically maximize the normalized axes sorted from
  smallest to largest.

This lexicographic minimax/maximin rule prevents one exceptional axis from
compensating for another weak axis without inventing cross-axis weights. Use an
exact solver, deterministic tie-break, zero accepted optimality gap, and no
manual member substitutions. Require:

```text
compact < ATLAS reference < diverse
```

on every primary axis. Mean pairwise distance corresponds to the MaxSum/variety
sampling objective discussed by
[Ploeger et al.](https://aclanthology.org/2026.cl-1.7/). This is preferable to
an informal greedy “farthest-point” procedure because the exact set-level
criterion and optimality can be audited.

The hard resource gate for every selected language `i` at maximum token budget
`D` is:

```text
D * p_i(S, alpha=0.3) <= available_post_validation_train_tokens_i
```

The selector must additionally match the reference English probability and
effective language count within tolerances frozen before membership is seen.

## 7. Required evidence before dataset sampling

The next selection is ready to promote only when the following package exists:

1. immutable K=200 source-frame and eligible-frame hashes;
2. the exact ordered K=196 eligible frame and its four rule-based exclusions;
3. pinned URIEL+, Modality Matching, and Glottolog versions and artifact hashes;
4. a tested paper-faithful latent-typology reconstruction and released-code
   sensitivity;
5. raw typological coverage, confidence, and imputation burden for every
   candidate and selected member;
6. pairwise distance coverage and correlations among all primary axes;
7. exact solver traces, runner-up margins, and deterministic replay;
8. primary-axis ordering and prespecified metric sensitivities;
9. tokenizer characters/bytes per token, vocabulary coverage, and pairwise
   subtoken overlap;
10. corpus size/domain/source, sampling share, expected passes, English share,
    and effective-language-count diagnostics.

Tokenizer overlap is a plausible mechanism of the total pipeline effect, not
an intrinsic linguistic-distance axis. It should be measured because controlled
work shows that vocabulary overlap affects transfer
([Kallini et al.](https://aclanthology.org/2025.findings-emnlp.1153/)) and that
tokenizer choice can change both model quality and training cost
([Ali et al.](https://aclanthology.org/2024.findings-naacl.247/)).

## 8. Reviewer-facing wording

Use:

> We compare an ATLAS reference mixture with preregistered compact and diverse
> K=12 mixtures drawn from the frozen Stage-1 K=200 corpus frame. Compactness
> and diversity are operationalized jointly, without cross-axis averaging, over
> structural typology, genealogy, and the writing system instantiated in the
> training corpus. All arms use the same corpus policy, tokenizer, alpha=0.3
> sampler, model, token budget, and training recipe, with matched English share,
> mixture effective size, and no additional corpus cycling.

The supported claim is:

> the pipeline-conditional contrast among these three specific K=12 mixtures.

Do not claim:

- the globally least or most diverse twelve languages;
- a pure causal effect of intrinsic linguistic diversity independent of corpus
  and tokenizer properties;
- that K=200 contains every sufficiently resourced language; or
- that URIEL+ provides one universally validated language-distance composite.

## References

- [ATLAS](https://arxiv.org/abs/2510.22037)
- [URIEL and lang2vec](https://aclanthology.org/E17-2002/)
- [URIEL+](https://aclanthology.org/2025.coling-main.463/)
- [URIEL+ official repository](https://github.com/LeeLanguageLab/URIELPlus)
- [Modality Matching Matters](https://aclanthology.org/2026.eacl-srw.8/)
- [DistaLs](https://aclanthology.org/2025.emnlp-demos.23/)
- [A Principled Framework for Evaluating on Typologically Diverse
  Languages](https://aclanthology.org/2026.cl-1.7/)
- [What Is Typological Diversity in NLP?](https://aclanthology.org/2024.emnlp-main.326/)
- [When Is Multilinguality a Curse?](https://aclanthology.org/2024.emnlp-main.236/)
- [Match the Script, Adapt if Multilingual](https://aclanthology.org/2022.acl-long.106/)
- [A Reproducibility Study on Quantifying Language
  Similarity](https://aclanthology.org/2024.naacl-srw.25/)
- [False Friends Are Not Foes](https://aclanthology.org/2025.findings-emnlp.1153/)
- [Tokenizer Choice for LLM Training](https://aclanthology.org/2024.findings-naacl.247/)

## Implementation consequence

The existing K=50 v1 selection remains a reproducible provisional artifact,
but it should not be used to sample the final side-study corpus. The next code
change should introduce a new versioned K=200-source/K=196-eligible selection
authority, retain v1 unchanged for provenance, implement the paper-faithful
typology matrix and its sensitivity, regenerate both K=12 sets, and run the
full diagnostic and deterministic-verification package before any training
launch.
