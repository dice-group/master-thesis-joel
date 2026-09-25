# Publication-readiness contract

This page defines the maintained public-review surface without changing the
repository's private licensing status.

## Scientific authority

- The current Stage 1 working manuscript for the paper-analysis workstream is
  `external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/`
  at pinned thesis revision `aa9de18bdfe25354a34d1390a1645fa590af8522`. Its current sections and saved evidence,
  not a historical notebook, define the analysis scope.
- Earlier `stage1_paper/`, `stage1_paper_scaling_law/` and `stage1_paper_naacl2027/`
  directory references describe historical versions and are absent from this
  thesis revision. Alternative narratives are not independent experiments or
  simultaneous submission candidates. This path correction does not imply
  publication acceptance or change the private distribution boundary.
- Current reproducibility entrypoint: [six topic-owned analysis modules](../result_analysis/README.md).
  The versioned v2 profile names RN14 as final while preserving RN13's original
  selection receipt and M6-ND allocation attribution. See the explicit
  [recalculated-versus-retained coverage](../result_analysis/coverage.md).
  The prepared local evidence bundle is private and contains source provenance;
  it is **not** an anonymized reviewer bundle. The current explicit export is
  `configs/publication/stage1_reviewer_bundle_v2.json`; build it using
  [the paper guide](paper_reproduction.md). Its original inputs remain unchanged.
- Unrelated Stage 2 architecture-comparison evidence is thesis-only. The L26
  prediction stress test is part of Stage 1 and remains in the reviewer bundle.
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
also carry a digest of numeric and categorical scientific columns; explicitly
listed historical provenance fields are the only exceptions. Full replay
must pass after relocation with no access to the original workspace.

## Distribution boundary

This repository remains private and intentionally has no public-source license.
Do not interpret access to the code as a license grant. The anonymized reviewer
bundle includes a notice describing the same boundary and contains only the
files selected by its manifest.
