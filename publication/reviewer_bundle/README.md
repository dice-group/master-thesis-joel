# Stage 1 reviewer bundle

This template belongs to `configs/publication/stage1_reviewer_bundle_v1.json`,
whose manuscript paths describe an earlier paper revision. It is not a ready
export of the current paper; see [publication readiness](../../docs/publication_readiness.md).
Keep the access notice with any bundle. Packaging and anonymization require a
separate review before distribution.

This bundle contains the anonymous Stage 1 manuscript, its claim/evidence
ledger, deterministic presentation code, the sealed analysis tables consumed
by that code, and only the tests that guard the included scientific surface.
Stage 2 is deliberately excluded.

`BUNDLE_MANIFEST.json` records both the private source hash and delivered hash.
Most files are byte-identical. Text files containing workstation or cluster
paths are path-redacted; those rows list their redactions explicitly. For a
redacted Parquet file, the manifest also seals a projection of every non-text
scientific column. `SHA256SUMS` seals the delivered bytes.

The bundle does not rerun training or refit the registered scaling law. From
inside the delivered bundle, use an environment with the pinned `analysis`
dependencies from `pyproject.toml` and verify its bytes and scientific
projections with:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python -m \
  multilingual_megatron.devtools.build_stage1_reviewer_bundle \
  --verify-only --output-dir .
```

The source and delivered hashes intentionally differ when anonymization changes
provenance strings. Verification therefore uses the delivered hash and the
sealed scientific projection rather than falsely comparing the redacted file
to its private-source hash.

From the full private checkout, run the narrow included analysis tests with:

```bash
PYTHONPATH=src:. python -m unittest \
  tests.test_stage1_deep_analysis \
  tests.test_stage1_fit_selection \
  tests.test_stage1_fit_interaction_nested \
  tests.test_stage1_b_seed_confirmation \
  tests.test_stage1_lr_confirmation_workflow \
  tests.test_publication_tools
```
