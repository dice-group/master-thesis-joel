# Stage 1 reviewer bundle

This bundle contains the anonymous Stage 1 manuscript, its claim/evidence
ledger, deterministic presentation code, the sealed analysis tables consumed
by that code, and only the tests that guard the included scientific surface.
Stage 2 is deliberately excluded.

`BUNDLE_MANIFEST.json` records both the original source hash and bundled hash.
Most files are byte-identical. Text files containing workstation or cluster
paths are path-redacted; those rows list their redactions explicitly. Numeric
tables are not rewritten. `SHA256SUMS` seals the delivered bytes.

The bundle does not rerun training or refit the registered scaling law. From a
full private checkout, verify paper artifacts with:

```bash
python external/research/master_thesis/stage1_paper/scripts/generate_jointmoe_x1_artifacts.py --verify-only
```

From the full private checkout, run the narrow included analysis tests with:

```bash
PYTHONPATH=src:. python -m unittest tests.test_stage1_deep_analysis tests.test_publication_tools
```
