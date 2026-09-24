# Additional multilingual benchmarks for the Stage 1 models

Initial review completed 2026-09-21; its public inventories were downloaded on
2026-09-20. This is a literature, language-coverage, and representative-data
audit. The initial review preceded the candidate evaluations; the
[first results](candidate_results.md) now document the completed pilot and a
partial snapshot of its expansion. The follow-up below assesses further
additions; none of those further additions has been evaluated in this audit.

Subsequent preparation and the complete source-row audit are documented in the
[A40 pilot](../../docs/stage1_candidate_benchmark_pilot.md). That audit identified
28 empty-option X-CSQA questions and 2,336 unusable XCOMPS pairs, beyond the
representative-file checks in this initial assessment.

**Initial recommendation: add MultiBLiMP first, pilot X-CSQA and XCOMPS, and use FLORES
reference-text loss for an external broad-language check.** SIB-200 and Global
PIQA are useful supplements, with material protocol or sample-size limitations.
Our existing suite is defensible, but it underrepresents linguistic competence
that can be measured directly in pretrained base models. Replacing it after
seeing its results would weaken the interpretation; a disclosed supplementary
evaluation is preferable.

## Follow-up after the first pilot: ARC Easy, Taxi1500 and external loss

Assessment updated 2026-09-21. **Prioritize broader ARC Easy for the downstream
question and external-text loss on FLORES/NTREX for the central loss finding.
Pilot SIB-200 and Taxi1500 as complementary classification tasks.** The first
pilot shows useful agreement learning, smaller semantic/commonsense gains,
and task-dependent coverage interactions. An extension should test missing
capabilities and generalization, with protocols fixed before expert contrasts
are inspected; its value does not depend on obtaining favorable results.

The source/metadata audit is under
`outputs/benchmark_review/candidate_extensions_20260921/`. It records pinned
API responses, source URLs, hashes, language mappings and representative split
checks in `audit_receipt.json` and `coverage_and_split_audit.json`. Training
inventories were reloaded from the hash-verified Stage 1 release. These are
inventory/representative-file checks, not a full launch-readiness audit.
The later DICE harness review below additionally checks every FLORES devtest
sentence with the frozen study tokenizer and identifies an existing Taxi label
reconstruction implementation; that does not establish usable Taxi coverage.

| Addition | Conservative overlap K12 / K50 / K200 | What it would test | Main limitation |
|---|---|---|---|
| EU20 ARC Easy, additional translations | 6 / 10 / 20 | Whether the existing English science-QA signal extends to shared European languages | Translation errors; full item audit needed |
| FLORES monolingual reference-text loss | 12 / 50 / 144 | Whether expert/language-coverage loss effects extend to another evaluation source | Not translation ability; shares a source family with SIB and Belebele |
| NTREX monolingual news-text loss | 12 / 44 / 99 | A second external source with document context | Conservative language-level matches; scripts/varieties need verification |
| SIB-200 | 12 / 50 / 144 | Broad topic understanding and gains on newly trained languages | 204 official test items per language; few-shot/probe protocol matters |
| Taxi1500 | Public raw-corpus matches: 12 / 38 / 81; usable labeled overlap pending | Semantic topic classification and cross-lingual breadth | Roughly 100 official test items/language, restricted domain, release/split reconstruction |

**ARC Easy is already evaluated.** The completed original campaign contains
English plus Amharic, Hausa, Northern Sotho, Swahili, Yoruba and Zulu. Only
English belongs to K12. At D, its character-normalized E32−E1 gain is +3.66 pp
at K12 and +2.31 pp at K200. This is a usable existing signal whose multilingual
scope can be improved. The 20 EU20 translation files include German, French,
Italian, Polish, Portuguese and Spanish, expanding the common-K12 ARC cohort
from one to seven languages when English is retained. They would bring the
whole ARC family to 27 evaluated languages, including the existing African
variants; not all of that combined family is in the K200 training set.

The inspected German file contains all 2,376 test rows, including five rows
with empty options. Record and exclude invalid rows under the existing policy,
after auditing every language. A recent EU20 quality study also documents
structural and translation defects. Treat EU20 Easy as an extension of the ARC
family, not an independent new science benchmark; translated copies are not
independent questions. [EU20 data](https://huggingface.co/datasets/Eurolingua/arcx),
[EU20 paper](https://arxiv.org/html/2410.08928v1),
[translation audit](https://aclanthology.org/2026.lrec-1.710/).

**Taxi1500 is worth a pilot, but its name overstates the immediately usable
coverage.** The paper's three-shot evaluation reports 46% average accuracy for
BLOOM-560M over 64 selected languages, a relevant small-model precedent, with
different training history from ours. Its encoder zero-shot-transfer results
instead follow English supervised fine-tuning; these protocols are distinct.
[Taxi1500 paper, sections 5 and H](https://aclanthology.org/2025.naacl-short.36.pdf).

The downloaded official English files contain 860 train, 106 development and
111 test verses, with disjoint IDs; the test majority baseline is 29/111 =
26.13%, versus uniform guessing at 16.67%. Use accuracy and macro-F1 plus the
majority baseline. The public HF raw-text configurations conservatively match
81 training identifiers, but their schema has text/metadata without labels or
verse IDs. That inventory is not a ready labeled benchmark. The official
corpus release and verse-key reconstruction need checking before promising
usable coverage. Bible content, repeated translated verses and possible
pretraining overlap constrain interpretation. Preserve verse IDs across splits,
languages and editions. A full official test run still has limited per-language
precision; a larger pooled evaluation would be a separately declared protocol.
[Official split files and preprocessing](https://github.com/cisnlp/Taxi1500),
[public raw corpus](https://huggingface.co/datasets/cis-lmu/Taxi1500-RawData).

**External loss is the most direct next check of the main finding.** Score
reference text monolingually, without a translation prompt, and compare models
within each language using NLL and bits per UTF-8 byte. Report fixed-cohort
expert and K contrasts; avoid treating absolute cross-language token losses as
intrinsically comparable. FLORES devtest has 1,012 aligned segments. NTREX
provides news references with 1,997 sentence positions in 123 documents, whose
boundaries were verified from the official file. Its overlap count excludes
unresolved macrolanguage/script matches and collapses regional/alternate
references. Use document-level grouping for uncertainty and context.
[FLORES](https://github.com/facebookresearch/flores/blob/main/flores200/README.md),
[NTREX](https://github.com/MicrosoftTranslator/NTREX).

FLORES and SIB each add 31 training languages beyond the current nine-family
union of 122 under the existing mapping policy. However, SIB and Belebele both
derive from FLORES, so these are different measurements on a related source
family, not three independent evaluation corpora. NTREX adds a separate news
source. Source separation alone does not establish absence of pretraining
contamination. [SIB-200](https://aclanthology.org/2024.eacl-long.14/),
[Belebele](https://huggingface.co/datasets/facebook/belebele).

For SIB, start with fixed train-only demonstrations and label-likelihood
scoring, and report macro-F1, accuracy, label bias and demonstration sensitivity.
The inspected 204-row English test has a 25% majority baseline, considerably
above the seven-class uniform baseline of 14.29%. A frozen-representation probe
could answer a separate question if prompt interpretation dominates, but
would not be interchangeable with the present zero-shot task scores.

Multilingual LAMBADA remains a useful smaller addition: 5,153 items each in
English, French, German, Italian and Spanish, directly probing context-based
word prediction with exact match and target-word loss. It adds no coverage
beyond current languages. Global PIQA remains a culturally useful secondary
option, but its roughly 100-item official variants do not solve precision.
PAWS-X adds paraphrase/word-order discrimination, but its few-shot/probe
protocol must be validated for these small base models and its coverage is
only seven languages. [LAMBADA](https://huggingface.co/datasets/EleutherAI/lambada_openai),
[Global PIQA](https://huggingface.co/datasets/mrlbenchmarks/global-piqa-parallel),
[PAWS-X](https://github.com/google-research-datasets/paws/blob/master/pawsx/README.md).

The strongest next package is therefore ARC Easy expansion plus external loss
on FLORES and NTREX, followed by a bounded SIB/Taxi classification pilot using
the existing eight A/D × E1/E32 × K12/K200 final-checkpoint identities. Evaluate
every valid official test item, retain all pilot outcomes, and keep the existing
suite. Exact prompts, scoring, exclusions and example selection need freezing
before GPU evaluation. This assessment submits no further GPU jobs.

The paper's headline attenuation is measured at matched target-language
exposure. Additional final-only evaluations can test endpoint quality and
domain transfer, but cannot independently reproduce that matched-exposure
estimator or the full fitted scaling surface. A later targeted check on the
required training readouts and existing B seeds would address that question
more directly than simply increasing the number of benchmark families.

### FLORES loss and perplexity: recommended measurement contract

Use **monolingual reference-text likelihood** as the external predictive-modeling
check. This is a proposed protocol, not a completed evaluation. The existing
`flores_en_perplexity` harness task and `stage2_flores.py` helper condition on a
source-language translation prompt; their numbers would answer a different
question. A monolingual run should predict each sentence using its preceding
same-language text and a declared initial context token, with no translated
source or demonstrations. Freeze sentence/document boundaries, preprocessing,
context policy and special-token masking across checkpoints. For longer texts,
score every target exactly once under a declared rolling-context policy.

For one language, retain total negative log likelihood **S** in nats and the
corresponding scored-token count **T**, UTF-8-byte count **B**, and (where
meaningfully defined) word count **W**. Sum numerators and denominators over
the complete evaluation text before dividing; do not average sentence or
batch perplexities.

| Metric | Definition | Role |
|---|---|---|
| Raw token NLL | S/T | Direct predictive-loss comparison |
| Unigram-adjusted token loss | (S + sum log p_unigram(target))/T | Match the paper's response using the same frozen training-only reference |
| Bits per byte (BPB) | S/(B ln 2) | Main byte-normalized view |
| Token perplexity | exp(S/T) | Derived conventional display |
| Byte perplexity | exp(S/B) = 2^BPB | Derived display of BPB, not another experiment |
| Word perplexity | exp(S/W) | Optional diagnostic with a declared language-appropriate segmenter |

These definitions follow the likelihood-based perplexity convention.
[Perplexity documentation](https://huggingface.co/docs/transformers/en/perplexity),
[likelihood metric definitions](https://huggingface.co/docs/lighteval/en/metric-list).
Perplexities use raw likelihood, not the unigram-adjusted loss. A whitespace
word count is unsuitable as a uniform multilingual word definition: the local
helper uses a whitespace split, which is particularly misleading for Chinese
and Japanese. BPB uses a tokenizer-independent denominator, but UTF-8 encoding,
script and language distributions still prevent interpreting absolute BPB
differences across languages as pure model-quality differences.

Within a fixed language/text/context and the shared study tokenizer, T and B
are constant across checkpoints: BPB = token_NLL × T/(B ln 2). Therefore model
rankings are identical and linear loss contrasts differ only by this fixed
factor. A fixed unigram adjustment adds a model-independent offset. Exponentiating
to perplexity preserves ranks but changes differences and interactions. Equal-
language aggregation in different units can also reweight effects across
languages. Report per-language results and fixed-cohort summaries, fit/check
scaling in loss or BPB coordinates, and do not select a metric by agreement
with the desired effect. All these summaries can use one GPU likelihood pass;
additional denominators and the unigram reference are CPU calculations.

Closer agreement with validation-loss trends than with multiple-choice accuracy
is a reasonable hypothesis because both measure next-token prediction without
an answer-selection threshold. The new evidence is **generalization to FLORES
text**, not a conversion from nats to bits or perplexity. Changed domain,
translation style, context distribution and possible corpus overlap can affect
results. Agreement in ranking does not guarantee the same fitted coefficients
or expert-by-coverage attenuation. Keep the existing task-accuracy panel as
complementary evidence, and retain the matched-exposure/seed requirements above
for a direct replication of the paper's central interaction.

### DICE harness implementation audit and next campaign

Checked 2026-09-21. The installed `external/lm-evaluation-harness` is already
the DICE fork. Its clean checkout and the live GitHub default `main` both point
to `a5e45891a17dbd0d460090f25266b0e616bfad41`. This review covers that revision;
feature-branch implementations were not reviewed. Source hashes, public API
receipts and CPU checks are in
`outputs/benchmark_review/candidate_extensions_20260921/harness_assessment/`.
No new GPU evaluations or submissions were made for this assessment.

**Recommendation: reuse the DICE task definitions and metric conventions with
our native Megatron scorer. Prioritize monolingual FLORES plus the ARC Easy
language extension; add NTREX document loss next and pilot SIB/Taxi.** Our
Switch-MoE checkpoints do not have a validated HF export, so adopting the HF
command from a task README would add an unnecessary model-conversion question.
The existing frozen-request, token-cache, scoring and Slurm infrastructure is
the appropriate execution path.

| Component | What is already implemented | Required adaptation |
|---|---|---|
| FLORES | Translation-conditioned likelihood, corpus-weighted word/byte perplexity and BPB | A separate monolingual task with empty context, explicit start token and unchanged reference text |
| General text perplexity | `PerplexityTask`, WikiText/Pile rolling tasks, token-window utilities | Useful semantic reference for long documents; native rolling requests are not currently supported directly |
| SIB-200 | Dataset configurations, seven-label multiple choice, accuracy and weighted F1 | Freeze demonstrations/prompting, add macro-F1 and per-class/baseline diagnostics |
| Taxi1500 | Reconstructs official labeled splits against the released v3.0 corpus; chooses an edition by verse overlap | Audit the actual archive, enforce script/edition identity and exact split membership, replace another project's configuration discovery |
| ARC Easy | Existing question/answer template and accuracy metrics | Map and audit EU20 data, preserving the scoring protocol of our completed ARC family |

Sources: [FLORES task](https://github.com/dice-group/lm-evaluation-harness/tree/a5e45891a17dbd0d460090f25266b0e616bfad41/lm_eval/tasks/flores_en_perplexity),
[metric aggregation](https://github.com/dice-group/lm-evaluation-harness/blob/a5e45891a17dbd0d460090f25266b0e616bfad41/lm_eval/api/metrics.py),
[SIB task](https://github.com/dice-group/lm-evaluation-harness/tree/a5e45891a17dbd0d460090f25266b0e616bfad41/lm_eval/tasks/sib200),
[Taxi loader](https://github.com/dice-group/lm-evaluation-harness/blob/a5e45891a17dbd0d460090f25266b0e616bfad41/lm_eval/tasks/taxi1500/utils.py),
[ARC template](https://github.com/dice-group/lm-evaluation-harness/blob/a5e45891a17dbd0d460090f25266b0e616bfad41/lm_eval/tasks/arc/arc_easy.yaml).

**FLORES can use the existing ordinary likelihood path.** A fresh CPU audit of
the locally available, hashed original archive found:

| Scope | Language/script files | Sentences | Scored tokens | Longest sentence |
|---|---:|---:|---:|---:|
| Complete FLORES devtest | 204 | 206,448 | 11,192,732 | 763 tokens |
| Conservative study-language matches | 144 | 145,728 | 7,408,991 | 277 tokens |

Every file has 1,012 sentences. There are no empty sentences, unknown tokens,
special target tokens or sequences beyond the 2,048-token scoring limit.
These are tokenizer/data checks, not model results. Counts use original text
with line delimiters removed and the frozen SentencePiece tokenizer; they do
not apply additional whitespace cleaning. The translation helper's
`strip().replace("  ", " ")` would change 9,011 of these source sentences and
their byte denominators. Its behavior can be legitimate for its own declared
task but should not silently define this new protocol.

Use one request per sentence: `context=""`, `continuation=sentence`, with the
existing profile's context token ID 2. The native pair encoder supplies that
initial token, and only sentence targets contribute to NLL. Since every
sentence fits, this is also the single-window case of monolingual rolling
likelihood. No rolling implementation, sentence truncation or arbitrary
sentence concatenation is needed for this FLORES protocol. Keep sentence IDs
and available source/document groupings for uncertainty analysis.

The proposed full FLORES campaign covers all 204 varieties on all 82 final
checkpoints, with the 144 matched study languages forming the main scaling
analysis. Report the remaining varieties separately; an unresolved mapping
does not prove a language was absent from training. Unigram-adjusted loss is
available only where the study has a verified reference. The total is
16,928,736 sentence requests and 917,804,024 scored tokens, before startup and
calibration overhead. These workload counts are not GPU-hour estimates.
Preserve the requested one-benchmark-family × one-checkpoint job boundary:
82 single-GPU FLORES jobs, with all language results and all metric summaries
inside each job. NLL, adjusted loss, BPB and perplexity need one scoring pass.

For **NTREX**, retain the verified 123 document boundaries and evaluate document
text under an explicit context/window policy. The harness's HF rolling path
currently passes `context_len=1`; copying it does not imply maximal preceding
context for every predicted token. Declare the window policy rather than
calling all sliding-window variants equivalent. Native integration should
retain once-tokenized document IDs, token offsets, masks and a window-to-document
map, score each target once, then count each document's bytes once. Do not
decode and retokenize arbitrary token windows or count overlapping context
bytes repeatedly. Reuse native scoring/cache primitives, with window handling
owned by the benchmarking stage and the Stage 1 data/protocol specification
owned by the experiment layer. This extension is still implementation work.

**SIB and Taxi are useful starting points, not finished study protocols.** Both
DICE templates default to zero-shot English instructions and English label
likelihoods. Their `f1` is support-weighted F1, not macro-F1. Preserve that
distinction, add macro-F1 and majority baselines, and use training-only examples
if adding demonstrations. Taxi's published LLM evaluation uses three shots;
the DICE zero-shot default is not a reproduction of that result. Retain the
zero-shot reference as a diagnostic if comparing prompting protocols, and fix
the selected protocol before examining expert/coverage effects.

The Taxi loader substantially reduces the implementation gap identified above:
it already joins the pinned English labels to translated verses by ID. However,
edition selection uses only the ISO part of `lang_script`. A synthetic archive
check confirmed that requesting `srp_Latn` can select a Cyrillic edition when
that edition has more matching IDs. This is a demonstrated selection behavior,
not evidence that an actual released language is misselected. Its default
minimum of 900 matching IDs is across all splits, so it cannot certify full
test coverage. Cached builds also bypass a newly supplied minimum, missing
verses are omitted, and the generator expects `configs/lm_eval_tasks*.txt`
from the older project. Build once on CPU into a campaign-owned, hashed cache,
validate scripts and split IDs/counts, record every missing/invalid verse,
and use this study's language inventory. The actual v3.0 archive and language
coverage remain to be audited. The roughly 111-item official test limitation
remains even after successful reconstruction.

**Performance should be measured through the native runner.** DICE's HF
`batch_size=auto` probes memory with repeated synthetic token IDs and reduces
batch size on OOM; it does not establish the fastest batch or score stability
for our native MoE implementation. We already have length sorting, shared CPU
token caches and an optional native batch calibrator with throughput, memory
headroom and score-parity checks. Reuse those, calibrate on real representative
requests per architecture/GPU/length bucket, and freeze accepted schedules for
the campaign. Also check language-level loss and close classification margins
against the reference schedule: earlier Stage 1 trials changed some predictions
when batches grew. Do not infer speed from GPU-utilization percentage alone,
or reuse A40 throughput as an H100 measurement.

The CPU review confirmed the harness's corpus-weighted BPB/byte-perplexity
identity and exact target coverage in 18 synthetic rolling-window cases.
GPU numerical parity and throughput remain unmeasured for these new tasks.
The next implementation gate is complete data/protocol freezing followed by
the existing balanced eight A/D × E1/E32 × K12/K200 finals pilot; subsequent
expansion can reuse identical pilot results. A successful endpoint evaluation
still does not replace the matched-exposure and seed checks needed for the
paper's central scaling interaction.

### Prepared extension and measured startup checks

The subsequent preparation request is complete as of 2026-09-21 03:04 CEST.
The [operational package](../../docs/stage1_extension_benchmarks.md) freezes
FLORES, NTREX, ARC Easy EU20, SIB-200 and Taxi1500 across all 82 final
checkpoints: 410 separate single-A40 evaluation jobs. Its one-command submission
includes CPU collection and monitoring. Sixteen bounded architecture checks
completed successfully. Following explicit user authorization, the 410 full
jobs were submitted at 03:12 CEST as `3319493`–`3319902`, with collector
`3319903` and monitor `3319904`; launch and health receipts are in the package.

The full input inventories contain 204 FLORES, 128 NTREX, 20 ARC, 205 SIB and
877 usable Taxi language/script varieties. All valid available evaluation items
are retained. Taxi's cached released archive was recovered and fully audited;
the previous download gap is resolved. Conservative exact ISO/script matching
gives 76 study languages, so the earlier inventory-only coverage is not a claim
of usable released test coverage. Every unavailable verse and excluded edition
group is recorded. The official Taxi test still has at most 111 items per
variety. SIB and Taxi use a frozen, declared three-shot English-training-example
protocol with both macro-F1 and weighted F1.

NTREX now uses explicit cached document windows that cover every target once
and count bytes once per document. The complete cache validated 15,821 windows
and 12,572,158 target tokens with no truncation. The unchanged training-unigram
reference is hash-verified against the sealed validation analysis. Native GPU
parity, replica and dropless-routing checks passed for all 16 architectures.

Startup measurements project 170.3 A40-hours for all full evaluations, with a
broad 119.2–276.0-hour extrapolation range. Taxi contributes 69.6 hours centrally;
none of the five families exceeds the prepared per-job limits. Readiness
receipts and the frozen launch scripts are under
`outputs/stage1_benchmark_jointmoe/stage1_extension_full_a40_20260921_ready/`.
These are operational and numerical checks, not benchmark findings or evidence
that the new tasks support a particular expert/coverage effect.

## Exact overlap with our training languages

The table counts distinct corpus language identifiers, using the hash-verified
Stage 1 release, not benchmark marketing totals. Language aliases and regional
collapsing are declared below. These are conservative inventory matches;
item-level script, dialect, and translation checks are still required before
launch. In particular, a benchmark supporting a language does not establish
that the model has mastered its task.

| Candidate | K12 | K50 | K200 | Additional K200 languages beyond the current suite | Role |
|---|---:|---:|---:|---:|---|
| MultiBLiMP | 9 | 25 | 61 | 19 | First priority: grammatical agreement |
| X-CSQA | 12 | 16 | 16 | 0 | Commonsense pilot with a larger labeled split |
| XCOMPS | 7 | 16 | 17 | 0 | Complementary semantic minimal-pair pilot |
| X-CODAH | 12 | 16 | 16 | 0 | Secondary commonsense pilot; smaller labeled split |
| FLORES-200 reference-text loss | 12 | 50 | 144 | 41 | External predictive-modeling check, not task accuracy |
| SIB-200 | 12 | 50 | 144 | 41 | Broad topic-classification supplement |
| Global PIQA, parallel | 12 | 39 | 88 | 9 | Comparable questions across languages; small sample |
| Global PIQA, nonparallel | 12 | 41 | 89 | 9 | Culturally grounded supplement; small sample |
| XWinograd | 6 | 6 | 6 | 0 | Optional pronoun-resolution diagnostic |
| LAMBADA OpenAI multilingual | 5 | 5 | 5 | 0 | Optional contextual word-prediction diagnostic |
| LAMBADA multilingual StableLM | 6 | 7 | 7 | 0 | Broader translated LAMBADA variant; quality audit needed |

The current six families jointly cover 103 K200 training identifiers. MultiBLiMP
plus XCOMPS cover 12/29/65 at K12/K50/K200. All candidates in this audit together
cover 155/200 under this conservative policy: none resolves the remaining
coverage gap alone. Counts are not additive between benchmark families.

MultiBLiMP covers English, German, French, Hindi, Italian, Polish, Portuguese,
Russian, and Spanish in our K12 cohort. XCOMPS supplies Mandarin, Japanese,
and Vietnamese, alongside German, French, Russian, and Spanish. Its released
17-language repository has no English file; the original English COMPS would
be a separate addition. X-CSQA and X-CODAH both cover all K12 languages, plus
Arabic, Dutch, Swahili, and Urdu.

## Why these tasks fit, and where they remain limited

**MultiBLiMP is the strongest missing component.** It compares grammatical and
minimally altered ungrammatical sentences using model probabilities. Its scope
is agreement morphology, not all syntax or reasoning. Report pair accuracy
and the grammatical-minus-ungrammatical log-probability margin. The benchmark
has an Indo-European bias and uneven cell sizes; the pinned English file has
770 pairs, while some languages have only a few dozen or fewer. The local
harness warns that its normalization differs from the authors' implementation;
reconcile the pinned implementation and paper before freezing the scorer.
[MultiBLiMP paper](https://arxiv.org/html/2504.02768v4),
[dataset](https://huggingface.co/datasets/jumelet/multiblimp).

There is unusually relevant precedent: BabyBabelLM evaluates small models
trained on limited multilingual data. It finds useful MultiBLiMP performance,
while several other tasks, including XCOMPS, remain near chance. Its evaluation
uses probability comparisons for minimal-pair tasks and a different, fine-tuned
protocol for several classification/QA tasks. This supports adding a linguistic
probe; it does not establish that any new task will reproduce our expert-by-
coverage interaction.
[BabyBabelLM, evaluation and results sections](https://aclanthology.org/2026.eacl-long.152.pdf).

**X-CSQA is the most straightforward commonsense addition with all K12
languages.** Its labeled validation split has 1,000 questions per language and
five choices. X-CODAH has only 300 labeled validation questions and four
choices. The English public test files contain 1,074 and 1,000 questions,
respectively, but every answer key is empty. Use complete labeled validation
splits for a declared evaluation protocol; do not silently score unlabeled
test files or tune prompts on the same full evaluation set. FineWeb2 evaluates
these families with task/language-specific scoring choices, including PMI and
token normalization. They remain potentially difficult for our models.
[XCSR data](https://huggingface.co/datasets/INK-USC/xcsr),
[FineWeb2 Appendix E](https://arxiv.org/html/2506.20920v1#A5).

**XCOMPS tests semantic distinctions without requiring an instruction response.**
It contrasts valid concept-property statements with alternatives built from
different kinds of semantic distractors. It complements MultiBLiMP in both
content and language support. Use direct probability comparisons, report
continuous margins by distractor type, and account for repeated concepts when
estimating uncertainty. Translation quality and lexical-frequency preferences
need checking. BabyBabelLM's floor results make this a pilot candidate, not an
assumed solution to our floor problem.
[XCOMPS paper](https://aclanthology.org/2025.sigtyp-1.9/),
[released data](https://github.com/LinyangHe/XCOMPS).

**FLORES provides a useful external loss check across 144 training languages.**
Score the monolingual reference texts as held-out language modeling, with
within-language NLL or bits-per-byte contrasts and fixed language cohorts.
The devtest split contains 1,012 parallel segments. This checks whether our
predictive-modeling result extends to a different domain and aligned content;
it is not translation accuracy or independent evidence of task-solving
ability. Check training contamination and preserve document grouping. The
existing Stage 2 FLORES helper measures conditional translation loss and is
not interchangeable with this proposed protocol.
[Official FLORES-200 description](https://github.com/facebookresearch/flores/blob/main/flores200/README.md).

**SIB-200 adds broad coverage, but classification is not automatically easy
for a base model.** It has seven news topics. The inspected English files have
701 training, 99 development, and 204 test examples. Uniform guessing is
14.3%, but the majority-class test baseline is 25%; report both. Fixed few-shot
label likelihood is a possible separate protocol. Fine-tuning a classifier
would answer a different question from our current zero-shot evaluation.
SIB uses FLORES text, so these two are not independent evidence sources.
[SIB-200 paper](https://aclanthology.org/2024.eacl-long.14/),
[data](https://huggingface.co/datasets/Davlan/sib200).

**Global PIQA improves cultural coverage, but does not fix the 100-question
precision problem.** The official nonparallel split has 100 items per variety;
the parallel split has 103, except 101 for Ekpeye. They have two and four
choices, respectively. These are complete official splits, not a runner cap.
Use the authors' base-model cloze protocol and keep the two variants separate.
The parallel variant is better aligned with across-language comparisons;
nonparallel items measure additional culturally situated knowledge. The
repository's larger, uneven unsampled files would constitute a different
evaluation variant. The current local harness inventory predates the latest
release, so its existing task definitions are not a launch-readiness receipt.
[Global PIQA paper](https://arxiv.org/html/2510.24081v2),
[parallel data](https://huggingface.co/datasets/mrlbenchmarks/global-piqa-parallel),
[nonparallel data](https://huggingface.co/datasets/mrlbenchmarks/global-piqa-nonparallel).

XWinograd and multilingual LAMBADA are lower priorities for this workstream:
they add no training-language coverage beyond the existing suite. XWinograd
has very uneven counts, including only 83 French examples. LAMBADA offers
5,153 examples per language but covers only five languages in the OpenAI
variant; the seven-language StableLM variant needs a translation-validity
check for its final-word prediction task.
[XWinograd](https://huggingface.co/datasets/Muennighoff/xwinograd),
[LAMBADA OpenAI](https://huggingface.co/datasets/EleutherAI/lambada_openai),
[LAMBADA StableLM](https://huggingface.co/datasets/EleutherAI/lambada_multilingual_stablelm).

## Suggested next experiment

Freeze the task protocols before inspecting expert contrasts. Start with
MultiBLiMP, X-CSQA, and XCOMPS on the final A/D checkpoints at E1/E32 and
K12/K200: eight checkpoints. Evaluate complete labeled splits in the supported
K200 languages; distinguish trained and untrained languages at each K. Use
fixed shared-language cohorts for K contrasts. This is a proposed bounded
pilot, not an already authorized new cluster campaign.

Judge suitability by task validity, above-baseline discrimination, sufficient
precision, and stability across size/language, not whether E32 wins or a
correlation becomes positive. Retain all pilot outcomes. Freeze any final
supplementary suite with the exploratory selection disclosed, and then expand
to the intended checkpoint grid. Complete small splits still have limited
precision; translated questions, shared concepts, and grammatical templates
also reduce independence. Report item-level paired uncertainty and retain the
one-seed limitation.

For the paper, retain the original six-family results and the strongest current
HellaSwag/StoryCloze/English-ARC evidence. Add a separate linguistic and semantic
evaluation panel rather than replacing the existing aggregate. Additional
benchmarks cannot establish matched-target-exposure downstream attenuation
from a fixed-total-token, final-checkpoint comparison.

## Mapping and audit provenance

Language-script codes are matched after case normalization. Declared aliases
are `cmn_Hans`/`zho_Hans` → `cmn_Hani`, `est_Latn` → `ekk_Latn`, `pes_Arab` →
`fas_Arab`, `tgl_Latn` → `fil_Latn`, and `grn_Latn` → `gug_Latn`. For the ISO-only
MultiBLiMP inventory, use unique corpus-language matches plus `est` → `ekk`
and `lav` → `lvs`. These are language-level matches or stated proxies, not
proof of identical dialect distributions. Macrolanguage configurations such
as `bua`, `sqi`, `hbs`, and `uzb` remain uncounted pending item-level resolution.
Traditional-Chinese/Cantonese script aliases also remain uncounted. Regional
PIQA variants count once per corpus language, not as independent language
coverage. LAMBADA's duplicate `default` and SIB's spurious `nqo_Nkoo.zip`
configuration are excluded. Short-code mappings are fully exported.

The audit validates the sealed training table and existing 103-language
coverage artifact, pins eight Hugging Face inventories and the XCOMPS tree,
and verifies SHA-256 receipts for 16 representative data files. This does not
constitute a complete multilingual question-quality audit. The output contains
every mapped and unmatched code, new-language lists, source revisions/hashes,
representative row/label counts, and the exact training inventories.

Canonical audit directory:
`outputs/benchmark_review/full_final_scaling_20260920_v2/candidate_audit_20260920/`.

Reproduce from its frozen `sources/` directory:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  conda run --no-capture-output -n bridge-train python \
  -m result_analysis.stage1_full_benchmark_scaling_20260920.candidate_coverage \
  --root . \
  --sources outputs/benchmark_review/full_final_scaling_20260920_v2/candidate_audit_20260920/sources \
  --existing-analysis outputs/benchmark_review/full_final_scaling_20260920_v2 \
  --output /tmp/stage1_candidate_coverage_reproduction
```

The live audit used this cluster's explicit `bridge-train` environment prefix.
