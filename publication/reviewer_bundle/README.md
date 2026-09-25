# Reproduce the Stage 1 paper

This anonymous supplement contains CPU analysis code, 195 observation/fit/
prediction/metadata inputs, and 14 retained manuscript figures and tables.
No GPU, cluster account, private submodule, model weights or raw corpus is
required. The L26 endpoint is included for the Stage 1 prediction stress test;
the separate Stage 2 architecture comparison is excluded.

## Quickstart

Use Python 3.12 on Linux. Create the environment and outputs **outside** this
directory so the delivered files remain unchanged. Dependency installation is
separate from replay time; after installation the smoke replay takes minutes.

```bash
sha256sum --strict --check SHA256SUMS
python3.12 -m venv ../paper-cpu
../paper-cpu/bin/python -m pip install -r envs/paper-cpu.txt
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
../paper-cpu/bin/python -m result_analysis.reproduce \
  --inputs inputs --output ../paper-smoke --mode smoke
../paper-cpu/bin/python -m result_analysis.reproduce \
  --inputs inputs --output ../paper-full --mode full
```

Every output must be a new directory. Smoke verifies all inputs and runs the
central response and prediction analyses (30 checks). Full runs all six topics
plus study inventory (845 checks), generates fresh review tables/figures and
verifies/copies the 11 retained figure PDFs and three manuscript tables.
`summary.json`, per-topic `checks.csv` and `receipt.json` record actual checks,
inputs, source hashes, software versions and output hashes.

The main law is **RN14-stored-reuse**. The fitted allocation illustration uses
**M6-ND**. Observed allocation and language-preservation estimates come from
measured curves. These are distinct results, not interchangeable predictors.
See [the claim map](result_analysis/coverage.md) and
`configs/result_analysis/paper_reproduction.json` for result and asset ownership.

## Scope and provenance

Replay recomputes numerical summaries and coefficient predictions. It does
not rerun training, GPU benchmark scoring, optimizer refitting, historical
bootstrap draws, raw routing counts or every original figure-layout script.
Retained numerical inputs and assets are identified explicitly. Checkpoints
and languages remain nested measurements, not new training replications.

Only historical provenance strings and manuscript comments are anonymized.
Active manuscript text and scientific table annotations remain unchanged.
`BUNDLE_MANIFEST.json` records source and delivered hashes. Table projections
protect **categorical identities as well as numeric values**; the listed
provenance columns are the only exceptions. Opaque `source:` identifiers retain
equality between historical paths but are never opened by replay. Active input
paths resolve inside `inputs/`, so the directory can be moved freely.

Optional integrity and actual-input smoke tests:

```bash
MMS_PAPER_INPUTS=inputs ../paper-cpu/bin/python -m unittest \
  tests.test_stage1_paper_evidence tests.test_paper_reproduction
```

The manuscript sources in `inputs/paper/` document the binding revision;
this supplement does not include the private thesis project or its Git history.
The paper's settings describe the full training experiment. Access and
third-party restrictions are stated in [NOTICE.md](NOTICE.md).
