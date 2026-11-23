# Selection of the compact and diverse 12-language sets

The language-composition experiment trains two alternative 12-language sets next to the
reference (ATLAS) set: a compact set of closely related languages and a diverse set. This
document describes how they were selected.

## Method

- **Candidates:** the 200-language set minus four languages without complete metadata
  (`hyw_Armn`, `epo_Latn`, `ido_Latn`, `srd_Latn`), leaving 196.
- **Distance:** the mean of four normalized distance matrices: typology and geography
  (URIEL+), genealogy (Glottolog 5.2.1) and script (FineWeb2 labels).
- **Objective:** minimize (compact) and maximize (diverse) the mean pairwise distance within the
  set, solved exactly as a mixed-integer program (SciPy/HiGHS, gap 0).
- **Constraints:** English is included, its sampling share stays within 0.005 of the reference
  set (τ = 0.3 sampling), the effective number of languages stays within 0.25, and every
  language has enough data for 32B training tokens.
- **Check:** compact < reference < diverse on the combined distance and on each of the four axes.

Inputs: `configs/language_groupings/thesis_fw2_v2_k200.json` (candidates),
`configs/language_groupings/thesis_fw2_v2_k012.json` (reference) and
`configs/scaling_law/multilingual_moe_ab_v2/language_composition_selection_v2.json` (settings and
pinned external sources). The selection result is
`data/language_composition_selection_v2/selection_manifest.json`.

## Result

| Set | Languages |
|---|---|
| Reference | `deu eng spa fra hin ita jpn pol por rus vie cmn` |
| Compact | `deu eng spa fra ita nld por ron rus swe cmn dan` |
| Diverse | `arb deu eng spa fra hin jpn kor por rus tha cmn` |

| Set | Combined | Typology | Genealogy | Geography | Script | English share | Effective K |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compact | 0.423 | 0.569 | 0.595 | 0.209 | 0.318 | 0.197 | 9.85 |
| Reference | 0.553 | 0.642 | 0.629 | 0.366 | 0.576 | 0.194 | 9.83 |
| Diverse | 0.635 | 0.646 | 0.643 | 0.404 | 0.848 | 0.198 | 9.62 |

The compact and diverse sets share seven languages. Script contributes most of the difference
between them, and the diverse set exceeds the reference only slightly in typology. The sets are
compact and diverse under this combined distance, not in an absolute sense.

## Commands

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.studies.language_composition select \
  --artifact-dir PATH_TO_PINNED_SOURCES --arm-workers 2 --solver-threads 1
PYTHONPATH=src:. python -m multilingual_megatron.experiments.studies.language_composition verify \
  --artifact-dir PATH_TO_PINNED_SOURCES --arm-workers 2 --solver-threads 1
```

The experiment trains each set at 190M active parameters with 1, 16 and 32 experts and three
seeds.
