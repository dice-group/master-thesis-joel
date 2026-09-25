# Language-composition analysis

This package analyzes the completed compact/diverse K12 side study. It performs
no training, refitting, or coefficient selection. The specification is
`configs/stage1_fit/language_composition_analysis_v1.json`.

## Result and scope

All 162 evaluations and 31,752 language losses are included. The original
diverse-minus-compact expert-gain contrast on the 177 languages absent from
training is +0.10214, −0.03723, and −0.04224 nats across three seeds. It supports
neither a consistent diversity advantage nor equivalence.

The secondary 16B prediction comparison uses the seven shared training languages.
Full-law composition-contrast RMSE is 0.01300 versus 0.01708 for coverage-only
(23.9% lower). Absolute RMSE slightly favors coverage-only, and separable M6 beats
Full in two of the three retained fits. The analysis followed inspection of the
empirical outcomes; it is not prospective validation.

The study tests one mixture pair, K12, the B active size, and three seeds.
Same-script/outside-family exposure is zero throughout, so the script coefficient
is untested. The 177 absent training languages are not a frozen-law prediction
panel. These results do not establish causal transfer or cross-size/K
generalization.

## Ownership

Five modules in
`src/multilingual_megatron/experiments/thesis/language_composition/analysis/`
have separate responsibilities:

- `workflow.py`: one CLI for preparation, replay, packaging, and paper export.
- `analysis_data.py`: verified evidence and consumed-exposure extraction.
- `analysis_models.py`: resolve retained fits and reuse existing predictors.
- `analysis_statistics.py`: paired contrasts and three-seed summaries.
- `analysis_reporting.py`: generated reports, tables, and figures.

These boundaries follow the [engineering contract](engineering_contract.md).
There is no new framework or duplicate fitting implementation. Two test modules
cover scientific invariants and source bindings; the existing Stage 1 science
suite includes both.

## Reproduce

From the repository root, use the `bridge-train` environment:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m multilingual_megatron.experiments.thesis.language_composition.analysis.workflow verify
PYTHONPATH=src:. conda run -n bridge-train python -m unittest tests.test_language_composition_analysis tests.test_language_composition_analysis_bindings
```

If the conda wrapper cannot access its environment directories, use the configured
interpreter from that same environment.

The default completed output is `result_analysis/stage1_language_composition_v1/`.
For a new run, use the same CLI with `prepare --output NEW_DIRECTORY`, then
`analyze --output NEW_DIRECTORY`. Preparation requires the original campaign
artifacts referenced by the specification; verification uses portable sufficient
statistics. Completed analyses are immutable. The CLI also provides
`package --archive NEW_ZIP` and `export-paper --paper PATH`; differing existing
exports are rejected.

Inputs and fits are bound by `freeze.json` and `inputs/manifest.json`.
`completion.json` binds generated results and numerical source files.
`derived/REPORT.md` contains every retained predictor, horizon, and unfavorable
diagnostic. Seed summaries average fit-level scores, not predictions; the three
historical fits are sensitivity checks, not independent replications.

The portable replay is
`outputs/paper_artifacts/language_composition_20260911/replay.zip`.
It contains original provenance paths and is not anonymized. Paper changes and
the final anonymous submission package are separate work packages.

## Staging validation — 13 September 2026

55 relevant tests passed, including all 17 analysis/provenance tests. Verification
reproduced all derived statistics and 511,200 historical predictions. All 24
frozen fits and all 22 bound numerical source files remain unchanged. This
package preserves the verified implementation; only the handoff documentation
was shortened. The original handoff is archived at
`outputs/paper_artifacts/language_composition_20260911/analysis_handoff_before_staging_20260913.md`.
