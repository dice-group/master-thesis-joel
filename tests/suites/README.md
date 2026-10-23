# Curated test surfaces

Run a maintained portable suite with:

```bash
conda run -n bridge-train env PYTHONPATH=src:. \
  python -m multilingual_megatron.devtools.run_test_suite core_pipeline
```

- `core_pipeline.txt` protects repository validation, pipeline contracts,
  state, data policy, and the fixture-scale execution path.
- `stage1_science.txt` protects the current Stage 1 data, registered model
  selection, robustness, and analysis contracts.
- `stage2_active.txt` protects maintained Stage 2 recipes, production
  contracts, continuation, and accounting logic.
- `stage3_active.txt` protects the Stage 3 K500 data selection and
  stored-capacity experiment contracts.
- `recovery_historical.txt` is opt-in. It retains specialized checks for
  recovery, migration, and completed campaigns without putting them in the
  default maintenance gate.
- `cluster.txt` is a boundary marker, not a runnable unittest suite. Follow the
  linked runbook only inside an explicitly authorized allocation.

Run all four maintained suites by naming them in one command. Full unittest
discovery remains available for specialized changes, but it is not the default
cleanup or publication-readiness gate. A test should move with its experiment's
lifecycle; deleting an implementation is the only reason to delete its test.
