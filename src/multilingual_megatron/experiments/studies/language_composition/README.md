# Language-composition experiment

One implementation package owns the complete compact/diverse K12 experiment:

- `selection/`: constrained language-set selection and receipt verification.
- `data/`: corpus planning, preparation and artifact checks.
- `training/`: scheduling, training contracts and execution checks.
- `analysis/`: frozen predictions, statistics and reporting.
- `study_contracts.py`: shared study constants and artifact identities.

Run the corresponding stage with `python -m` and the module below (use the
`bridge-train` environment with `PYTHONPATH=src:.`):

```text
multilingual_megatron.experiments.studies.language_composition.selection
multilingual_megatron.experiments.studies.language_composition.data
multilingual_megatron.experiments.studies.language_composition.training
multilingual_megatron.experiments.studies.language_composition.analysis
```

Append `--help` for stage-specific commands. The existing selection command
`language_composition` remains available. The separate study package has been
retired; use the stage commands above for current work.

Historical receipts, manifests, fits and source hashes remain unchanged.
Use their recorded source revisions for exact historical source recovery;
new runs bind the relocated implementation and write new receipts. Verification
of existing numerical results does not rewrite historical provenance.
