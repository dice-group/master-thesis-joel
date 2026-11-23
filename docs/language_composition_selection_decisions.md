# K12 language-composition selection

Date: 2026-08-30

Status: **selection and corpus sealed; bounded smokes completed but failed the
performance-stability gate; production is not authorized**

This is the canonical decision and handoff for the language-composition arm of
the multilingual MoE scaling study. It replaces the provisional K50/V1
selector and the exploratory approach notes. The sealed evidence is
`data/language_composition_selection_v2/selection_manifest.json`.
The downstream data, training, evaluation, and authorization contract is
`docs/records/stage1_language_composition_protocol.md`.

The selection is not the current blocker. Its receipt, both grouping files,
and all seven recorded selector-source hashes still match. The active blocker
is the downstream real-data throughput gate documented in the side-study
protocol; do not change or rerun the selector while diagnosing that systems
issue.

## Decision

Use the strict K196, four-axis, resource-matched solution as the main K12
compact/diverse contrast:

- candidate frame: the frozen K200 grouping, minus four rule-based exclusions;
- unit: the FineWeb2 language-script identifier used by training;
- axes: typology, genealogy, geography, and script;
- aggregation: normalize each complete K196 distance matrix by its observed
  maximum, then average the four matrices with weights of `0.25`;
- objective: independently minimize and maximize mean within-set pairwise
  composite distance over the 66 unordered pairs in each K12 arm;
- solver: SciPy/HiGHS MILP with required relative MIP gap `0`;
- resource controls: require English, retain the global alpha-`0.3` sampler,
  keep English probability within `0.005` absolute of the reference, keep
  effective K within `0.25`, and require feasibility at 32B tokens without
  additional corpus cycling; and
- promotion: fail unless `compact < reference < diverse` on the composite and
  on every individual axis, and unless both frozen membership hashes replay.

There is no disjointness, overlap, or manual-substitution objective. Compact
and diverse are exact independent extrema of the declared within-set
construct.

## Frozen inputs

- K200 source: `configs/language_groupings/thesis_fw2_v2_k200.json`
- K12 reference: `configs/language_groupings/thesis_fw2_v2_k012.json`
- selection authority:
  `configs/scaling_law/multilingual_moe_ab_v2/language_composition_selection_v2.json`
- repository-owned K200 availability projection:
  `configs/scaling_law/multilingual_moe_ab_v2/language_composition_availability_v1.json`
- external sources: hash-pinned URIEL+, modality-matching, and Glottolog 5.2.1
  artifacts listed in the selection authority

The eligible K196 frame preserves K200 order and excludes `hyw_Armn`,
`epo_Latn`, `ido_Latn`, and `srd_Latn` before metric construction. Every
retained language must map unambiguously to Glottolog and have complete
four-axis coverage. The sole explicit mapping exception retains the corpus
identifier `fas_Arab` while mapping it to Western Farsi `west2369` (`pes`).
The small availability projection is hash-bound to the original 32B sampling
plan and was reverified against that full source plan when the result was
sealed. This keeps a merged checkout reproducible without versioning the
generated 259 KB pipeline artifact.

## Selected sets and evidence

Reference:

```text
deu_Latn, eng_Latn, spa_Latn, fra_Latn, hin_Deva, ita_Latn,
jpn_Jpan, pol_Latn, por_Latn, rus_Cyrl, vie_Latn, cmn_Hani
```

Compact:

```text
deu_Latn, eng_Latn, spa_Latn, fra_Latn, ita_Latn, nld_Latn,
por_Latn, ron_Latn, rus_Cyrl, swe_Latn, cmn_Hani, dan_Latn
```

Language-set SHA-256:
`552d8faf4ce09a5999741c1632c9685560d3a53b7336202d081abb43d634d5f9`

Diverse:

```text
arb_Arab, deu_Latn, eng_Latn, spa_Latn, fra_Latn, hin_Deva,
jpn_Jpan, kor_Hang, por_Latn, rus_Cyrl, tha_Thai, cmn_Hani
```

Language-set SHA-256:
`4491080d0787499774ebe9a7c0132459b43c5c3de6c6430853da19297bba5591`

| Set | Composite | Typology | Genealogy | Geography | Script |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 0.422723 | 0.569359 | 0.594505 | 0.208846 | 0.318182 |
| Reference | 0.553112 | 0.642390 | 0.628640 | 0.365661 | 0.575758 |
| Diverse | 0.635470 | 0.645738 | 0.643367 | 0.404292 | 0.848485 |

Both solves terminated optimally with MIP gap `0`. All five directional gates,
all resource constraints, and both expected membership locks passed. A second
full solve rebuilt the four matrices, reproduced the selection identity
`20671b754c795dc37fbaca5608a19c1175477a6d2c12b4f8a398ee991dc30319`,
and verified both grouping files byte-for-byte.

| Set | English probability | Difference from reference | Effective K |
| --- | ---: | ---: | ---: |
| Compact | 0.1967795101 | +0.0030110257 | 9.8510691936 |
| Reference | 0.1937684844 | 0 | 9.8320768720 |
| Diverse | 0.1980751231 | +0.0043066387 | 9.6233332928 |

Compact and diverse share seven languages. This leaves 21 of 66 internal
language pairs unchanged and 45 of 66 changed in each arm. Report both facts;
overlap is not evidence of an optimizer error.

## Why this is the main option

The strict pair gives the strongest resource control among the tested designs
that also passes every modality-specific direction gate. Removing geography
left both memberships unchanged, so retaining it gives the simpler and more
defensible four-modality construct. Relaxing the English tolerance to `0.01`
or `0.02` reduced overlap, but the relaxed diverse arm fell below the reference
on typology (`0.623620 < 0.642390`). Tolerances `0.05` and `0.10` produced no
further membership change beyond `0.02`. Those results are sensitivity
evidence only and are not maintained selection workflows.

An exact six-language fixed-core design would answer a narrower
partner-replacement question. It is not the main design because it changes the
estimand and makes the sets hand-constrained rather than global extrema of the
declared construct.

## Interpretation boundary

Call these sets “compact and diverse under the frozen four-modality
composite.” Do not call them universal least/most diverse languages or a pure
causal intervention on intrinsic linguistic diversity. Geography is an
areal/contact proxy; script is a training-configuration feature. Corpus
quality, domain, topic, and tokenization mechanisms are not randomized away.

The contrast is also not balanced in magnitude across axes. Script supplies
most of the compact-to-diverse separation, and the
diverse-minus-reference typology margin is only `0.003348`. Passing every axis
is a minimum validity gate, not evidence of equal modality contributions.

## Downstream experiment contract

The intended confirmatory panel is composition `{reference, compact, diverse}`
by experts `{E1, E16, E32}` at the B model size, with three paired training
seeds. This is 27 independent training trajectories. Token-horizon readouts are
nested measurements, not replicates. Keep the shared tokenizer,
corpus-construction policy, alpha-`0.3` sampler, architecture, optimizer,
schedule, token accounting, and evaluation documents fixed across cells.

The primary outcome is equal-language macro held-out loss at 16B tokens on the
177 eligible languages absent from all three training mixtures. The primary
contrast is the seed-paired compact-versus-diverse difference in the
`loss(E1) - loss(E32)` gain. With three seeds, report all seed-wise values and
descriptive dispersion; do not claim formal significance from languages or
repeated readouts.

Before any training launch, freeze and hash the 177-language evaluation panel,
realized arm-level corpus manifests, shared tokenizer, run matrix, seed map,
software environment, and validation documents. Target and realized exposure
audits must pass. This selection receipt alone is not production authorization.

## Maintained commands

Selection:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.studies.language_composition select \
  --artifact-dir /path/to/hash-pinned-artifacts \
  --arm-workers 2 \
  --solver-threads 1
```

Independent verification:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.studies.language_composition verify \
  --artifact-dir /path/to/hash-pinned-artifacts \
  --arm-workers 2 \
  --solver-threads 1
```

The package under
`src/multilingual_megatron/experiments/studies/language_composition/` owns input
validation, distance construction, optimization, receipts, and the CLI. It
does not modify the stable pipeline or Megatron Bridge. Runtime locations are
explicit CLI arguments; scientific defaults live only in the versioned
selection authority.

## Maintenance-branch integration

The feature is implemented on top of `origin/maintenance/modular-pipeline`.
The sealed selector and active side-study workflow are registered in the
experiment lifecycle registry, and their focused tests are part of the
maintained Stage 1 science suite.
