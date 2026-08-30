# Publication-readiness contract

This page defines the maintained public-review surface without changing the
repository's private licensing status.

## Scientific authority

- The canonical Stage 1 manuscript is
  `external/research/master_thesis/stage1_paper/`.
- `stage1_paper_scaling_law/` is an internal alternative narrative over the
  same sealed evidence. It is not an independent experiment or simultaneous
  submission candidate.
- `stage1_paper_naacl2027/` is a legacy manuscript/template snapshot retained
  only for provenance.
- Stage 2 evidence is thesis-only and must not enter a Stage 1 reviewer bundle.
  Its current evidence index is `docs/stage2_status.md`.

## Refactor invariants

- Existing import paths, CLI entry points, schemas, numerical formulas, and
  default output locations remain compatible.
- Refactors must not rerun the Stage 1 training grid or silently refit a
  scientific model.
- Deterministic presentation regeneration may consume only sealed inputs and
  must verify their hashes before writing.
- Historical receipts remain immutable. Status documents may supersede an old
  projection but must not rewrite it as if it had always been known.
- Cluster launch checks are separate from portable CPU verification. No job is
  submitted merely to validate a refactor.

## Stage 1 claim language

- Describe the learning-rate result as a **bounded B-ladder-selected
  prescription**, not universal or independently confirmed optimization. The
  preregistered boundary gate remained inconclusive and hardware and seed are
  not independently crossed everywhere.
- Describe the main analysis as 64 distinct trajectory-level cluster units,
  not 64 independent replications. The units share the corpus, tokenizer,
  recipe, and mostly one training seed.
- Keep every conclusion conditional on the fixed decoder, tokenizer, corpus
  policy, sampler, router, and training recipe. Checkpoint, language, and
  readout rows remain nested observations.

## Verification layers

The checked-in suite manifests under `tests/suites/` separate core pipeline,
Stage 1 science, Stage 2 active, opt-in recovery/historical, and cluster
verification. `configs/experiments/registry.json` binds maintained experiments
to those suites and records sealed or archived work explicitly. Repository
configuration validation offers portable and full scopes. A reviewer bundle is
built into ignored `dist/` from an explicit Stage 1 whitelist and is rejected
if it contains Stage 2 material or absolute cluster paths. The delivered bundle
is self-verifying: byte hashes protect every file and redacted Parquet tables
also carry a digest of their non-text scientific columns.

## Distribution boundary

This repository remains private and intentionally has no public-source license.
Do not interpret access to the code as a license grant. The anonymized reviewer
bundle includes a notice describing the same boundary and contains only the
files selected by its manifest.
