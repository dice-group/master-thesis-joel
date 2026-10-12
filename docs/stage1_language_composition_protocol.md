# Stage 1 language-composition protocol

The completed side study uses the frozen selection and training specifications
under `configs/scaling_law/multilingual_moe_ab_v2/`. The selection manifest is
`result_analysis/language_composition_selection_v2/selection_manifest.json`.
See [the measured comparisons](../result_analysis/stage1_composition_coverage_20260920/README.md)
for the retained results.

## Question and claim boundary

The study asks whether K12 language composition changes the benefit of sparse
capacity when the sampling policy, model size, optimizer prescription,
tokenizer, token budget, and evaluation frame are held fixed.

The independent replication unit is the training seed. Languages and nested
checkpoint readouts are not independent replicates. The study reports no
language-level or readout-level significance test and does not claim that the
selected arms are universally least or most linguistically diverse.

## Frozen arms

The eligible frame is the frozen K200 tier minus `hyw_Armn`, `epo_Latn`,
`ido_Latn`, and `srd_Latn`, giving K196. Selection uses the equal-weight mean of
the normalized typology, genealogy, geography, and script distance matrices,
with English required, alpha `0.3`, English sampling probability within `0.005`
absolute of the reference, and effective K within `0.25` absolute of the
reference.

- Reference: `deu_Latn, eng_Latn, spa_Latn, fra_Latn, hin_Deva, ita_Latn,
  jpn_Jpan, pol_Latn, por_Latn, rus_Cyrl, vie_Latn, cmn_Hani`
- Compact: `deu_Latn, eng_Latn, spa_Latn, fra_Latn, ita_Latn, nld_Latn,
  por_Latn, ron_Latn, rus_Cyrl, swe_Latn, cmn_Hani, dan_Latn`
- Diverse: `arb_Arab, deu_Latn, eng_Latn, spa_Latn, fra_Latn, hin_Deva,
  jpn_Jpan, kor_Hang, por_Latn, rus_Cyrl, tha_Thai, cmn_Hani`

The compact and diverse arms share seven languages. That overlap is an outcome
of the independently solved constrained extrema, not an additional design
constraint.

Selection identity:
`20671b754c795dc37fbaca5608a19c1175477a6d2c12b4f8a398ee991dc30319`.

## Data contract

Both new arms use one common physical K200 successor release. For every
language, its physical capacity is the maximum required by the reference,
compact, and diverse 32B exposure plans. Arm-specific manifests expose only
the selected K12 prefixes and their exact alpha-`0.3` largest-remainder quotas.
This avoids treating corpus capacity or a second physical sample as part of the
composition intervention.

The incremental transition reuses 184 languages, expands 16, acquires source
documents for eight of those 16 (`arb_Arab`, `dan_Latn`, `hin_Deva`,
`kor_Hang`, `nld_Latn`, `ron_Latn`, `swe_Latn`, and `tha_Thai`), and decreases
none. Seventeen languages change arm exposure. The existing tokenizer and
canonical K1/K12/K50/K200 groupings are unchanged.

Acquisition requests 10% more source documents than the calibrated point
estimate for those same eight languages. This is an input-capacity margin only:
the physical token targets, alpha probabilities, largest-remainder exposure
quotas, validation policy, and exact zero-shortfall release gate are unchanged.
The generic bootstrapper retains its independent 10% runtime safety margin.

Completion must produce and seal all of the following under
`outputs/pipeline_runs/stage1_language_composition_data_v1/`:

- the common release and 32B sampling plan;
- the full Megatron data manifest;
- compact and diverse K12 Megatron data manifests;
- the exactly K196 validation manifest;
- the frozen cohort manifest, including the primary `unseen_177` panel;
- target-versus-realized exposure and corpus audits; and
- a CPU Megatron-reader smoke receipt.

## Model matrix

| Axis | Levels |
| --- | --- |
| Composition | reference, compact, diverse |
| Model | B ladder |
| Experts | E1, E16, E32 |
| Training seeds | 1234, 5678, 91011 |
| Readouts | 0.5B, 1B, 2B, 4B, 8B, 16B tokens |

This gives 27 complete trajectories. The nine reference trajectories are
hash-verified reuse from the completed JointMoE-x1 and seed-confirmation
workflows. Only the 18 compact/diverse trajectories are newly trained. The
JointMoE paper x1 learning-rate prescription remains fixed; this side study
does not select a new learning rate.

The reference checkpoints were trained against their predecessor sealed data
release. They are re-evaluated on the new common K196 validation release, but
they are a historical contextual arm rather than a newly randomized arm on
the successor corpus. The primary composition contrast is therefore the
paired compact-versus-diverse contrast: both are newly trained on the same
successor release and differ only through their arm-specific K12 manifest.
Any contrast involving the reference arm is descriptive.

One arm/seed wave runs at a time in this order:
`compact/1234`, `diverse/1234`, `compact/5678`, `diverse/5678`,
`compact/91011`, `diverse/91011`. E1, E16, and E32 may run concurrently within
a wave. A following wave depends on all three prior cleanup receipts. After all
six K196 evaluations for a trajectory, its trunk and five nonterminal branches
are removed; only the full-state 16B endpoint is retained.

The frozen DAG has 317 jobs: three data/storage preflights, four smokes, one
smoke gate, one smoke cleanup, one production authorization gate, 18 new
trunks, 108 new cooldown branches, 108 new-arm evaluations, 54 reference
reevaluations, 18 trajectory cleanups, and one summary. Production scope is 288
GPU jobs; the four smokes are separate and already bounded.

## Evaluation and analysis

Every one of the 162 readouts is evaluated on the same K196 validation
manifest. The primary cohort is the 177 K196 languages absent from all three
training arms. Secondary equal-language cohorts are `reference_only` (2),
`compact_only` (4), `diverse_only` (3), `reference_compact` (1),
`reference_diverse` (2), `compact_diverse` (0), `all_three` (7), and all K196.

The outcome is equal-language mean ATLAS-Tao unigram-adjusted held-out loss.
The stable evaluator additionally receives a deterministic 50-language
compatibility superset because it requires nested English/K12/K50 cohorts and
the compact K12 contains Danish outside the historical K50. That compatibility
cohort is infrastructure-only and is excluded from every reported analysis;
all reported cohorts are recomputed from the K196 per-language rows.
For arm `a`, seed `s`, and horizon `D`, define

```text
MoE_gain(a,s,D) = loss(a,s,E1,D) - loss(a,s,E32,D)
```

The primary contrast is

```text
MoE_gain(diverse,s,16B) - MoE_gain(compact,s,16B)
```

on `unseen_177`. Report the three seedwise values, their mean, sample standard
deviation, and range. The other horizons and cohorts are descriptive.


## Reproduction entry points

Selection, data preparation, and training are implemented in
`multilingual_megatron.experiments.scaling.language_composition`.
Use `python -m multilingual_megatron.experiments.scaling.language_composition.training.training_workflow --help`
for manifest validation and execution options. The frozen study specification is
`configs/scaling_law/multilingual_moe_ab_v2/study_spec_language_composition_v1.json`;
runtime and data profiles are in the same directory. Historical manifests
require their recorded source versions; new runs need new output directories.
