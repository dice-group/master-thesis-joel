# Reproduce the Stage 1 paper

The primary inexpensive path is released observations/predictions →
CPU analyses → tables, review figures and verification of retained paper assets.
The full experiment path is independent and substantially more expensive.

## Inputs and source authority

`configs/result_analysis/stage1_paper_v2.json` inventories 195 hash-bound files:
observations, realized exposure components, membership metadata, coefficients,
predictions, benchmark/routing summaries and manuscript inputs.
`configs/result_analysis/paper_reproduction.json` records the paper revision,
model identities, replay modes and hashes of all 14 manuscript assets.
Do not change expected hashes to admit different evidence.

The main prediction result is RN14-stored-reuse. The fitted allocation
illustration uses M6-ND. Observed allocation and preservation come from measured
curves. RN13's original selection record remains historical evidence.
[The claim map](../result_analysis/coverage.md) maps every main/appendix result
and inline table to its required inputs and replay scope.

The verified local author bundle is
`outputs/repository_cleanup/integration_20260925/evidence/`.
It is ignored and contains private provenance. Copy it without editing its
contents or obtain the anonymous reviewer export, whose manifest records
delivered hashes after provenance anonymization. No published download URL is
registered yet. The evidence is about 132 MiB before packaging; retained figure
assets are additional. Raw corpus documents, benchmark instances and weights
are not included.

## CPU replay

From a source checkout, install Python 3.12 dependencies as in
[the README](../README.md). `envs/paper-cpu.txt` pins direct and transitive
packages; `pip install --no-deps --no-build-isolation -e .` installs the CLI.
The root `result_analysis` modules are source-checkout code: an installed wheel
alone is insufficient. The anonymous export uses the equivalent module command.

```bash
mms-reproduce-paper --inputs PATH_TO_EVIDENCE --output NEW_OUTPUT --mode smoke
mms-reproduce-paper --inputs PATH_TO_EVIDENCE --output ANOTHER_NEW_OUTPUT --mode full \
  --paper-assets PATH_TO_PAPER_ASSETS
```

Smoke checks all input hashes, then executes capacity-response and prediction
replay (30 checks). Full executes those plus compute allocation, language
preservation, downstream evaluation, routing-summary analysis and study
inventory (845 checks). It copies the 14 **verified retained** manuscript assets
to its output; the topic directories contain newly generated review renders.
Full mode finds assets automatically in the pinned paper directory or the
reviewer export's `paper_assets/`.

Each topic remains independently runnable with
`python -m result_analysis.TOPIC --inputs PATH --output NEW_DIRECTORY`.
Use `PYTHONPATH=src:.` and one BLAS thread. The combined command simply calls
these same owners and their unchanged estimators. Outputs cannot overlap
inputs or overwrite prior results.

The seven-workflow baseline took about 46 seconds in the established local
environment; this is a measured replay time, not a fresh-install guarantee.
Use the new run's `summary.json` for actual runtime. No CUDA, Torch,
Transformers, Megatron, Slurm or private submodule is required for CPU analysis.
Results include per-topic `claims.json`, `checks.csv`, `receipt.json`, tables
and figures. Receipts bind source/dependency versions, input and output hashes.

All scoring memberships and tolerances remain in the existing numerical
checks. No cleanup changes fit equations, exposure, pooling, split boundaries,
regret feasibility, baseline missingness or displayed numbers. Retained
bootstrap intervals, raw-router summaries and historical numerical searches
remain labeled as retained; replay does not rerun them.

To prepare a new raw author bundle from the original source locations:

```bash
PYTHONPATH=src:. python -m result_analysis.evidence prepare \
  --profile configs/result_analysis/stage1_paper_v2.json --output NEW_EVIDENCE
PYTHONPATH=src:. python -m result_analysis.evidence verify --inputs NEW_EVIDENCE
```

Preparation needs the source paths recorded in the deployment profile;
verification/replay of an existing bundle is relocatable.

## Anonymous reviewer export

Build from the full source checkout after verifying the evidence and assets:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.devtools.build_stage1_reviewer_bundle \
  --inputs PATH_TO_EVIDENCE --output-dir dist/NEW_REVIEWER_EXPORT
PYTHONPATH=src:. python -m multilingual_megatron.devtools.build_stage1_reviewer_bundle \
  --verify-only --output-dir dist/NEW_REVIEWER_EXPORT
```

The current allowlist is `configs/publication/stage1_reviewer_bundle_v2.json`.
It includes current CPU dependencies, evidence and assets; it excludes Git
history, private submodule trees and unrelated Stage 2 campaigns.
The L26 prediction stress test remains part of Stage 1.
The old ICLR export configuration is recoverable from baseline commit
`42d9b3fc`; it is not a current export target.

Packaging changes only the new copy. Numeric and categorical scientific
columns must match exactly; only the explicit historical provenance fields
may change. JSON/text provenance paths become stable opaque identifiers.
Author notes in manuscript comments are omitted from the copy while preserving
TeX's comment markers and newline behavior; active text and table annotations
are unchanged.
All executable input paths resolve inside the export. The original and
delivered hashes, scientific projections and exact file inventory are recorded.
Run the exported README after moving it into an otherwise empty directory.
The delivered `SHA256SUMS` can be checked without installing any Python package.

Do not publish the private Git history as the anonymous artifact. Building and
local verification do not publish anything or grant a redistribution license.
The access notice travels with the export.

## Full experiment reproduction

This path requires separate data access and GPU resources. Start from the
pinned root commit and initialize its submodules as documented in
[onboarding](onboarding.md); use `scripts/env/create_bridge_train.sh`.
Keep scientific specifications unchanged and put new accounts, partitions,
paths and output roots in copied runtime profiles. Historical source-bound
execution packages must retain their original source snapshots.

| Step | Configuration/owner | Required handoff and checks |
|---|---|---|
| Acquire/split/sample | [Corpus strategy](multilingual_corpus_strategy.md), `configs/data_sources/fineweb2_v2_1_1_source_lock.json`, pipeline sampling stage | Pinned corpus revisions, document-level train/validation split, availability and language manifests; tokenizer sees training documents only |
| Tokenizer/tokenization | Pipeline `tokenizer_train`, `tokenize`, `audit`; [dataset card](stage1_dataset_validation_card.md) | Frozen shared tokenizer/hash; native bin/idx data; `megatron_data_manifest.json`; language membership and document/token counts |
| Grid and cooldowns | `configs/scaling_law/multilingual_moe_ab_v2/study_spec_jointmoe_x1_production_v1.json` and paired runtime; `stage1_ab_jointmoe_x1_production_workflow`, `stage1_c_jointmoe_x1_production_workflow`, `stage1_d_jointmoe_x1_production_workflow` | 4 sizes × 4 expert counts × 4 mixtures; shared training prefixes and endpoint-specific final-20% decay; retain optimizer/scheduler/checkpoint identity and exact consumed tokens |
| Seed/LR/composition controls | Original seed-confirmation and composition specs under that same directory; [composition protocol](stage1_language_composition_protocol.md) and [analysis index](stage1_analysis_index.md) | Preserve arm, seed, common languages, learning-rate rule and token stream; failed attempts remain distinct from accepted evidence |
| Validation and observation release | `stage1_release.contracts` / `stage1_release.builder`; `configs/scaling_law/stage1_jointmoe_analysis_v1/release_spec.json` | Exact blend-index exposure, raw/unigram-adjusted loss, language/configuration/endpoint IDs, architecture and physical-job accounting; verify 26,300 rows, 64 configurations and 400 dependent endpoints |
| External benchmarks | [Benchmark inventory](../configs/benchmarks/README.md): original full, candidate and extension profiles | Frozen requests, native checkpoint/scoring parity, tokenizer and language mapping, accepted calibration; retain raw scoring and aggregation separately |
| Routing diagnostics | `stage1_routing_repair`, `configs/benchmarks/stage1_routing_repair_final_v3.json` | Padding-corrected router counts, exact 60 sparse final checkpoints and fixed cohorts; preserve earlier failed diagnostics as history |
| Fixed model refits | [32-fit reproduction workflow](stage1_paper_refit.md) | Original bounds, Huber calibration, weighting, starts, split membership, solver checks and row-level predictions |
| Paper release | Versioned input profile followed by CPU replay above | New manifest and output namespace; compare with the submitted reference before making any scientific replacement |

Module names in the table are under
`multilingual_megatron.experiments.thesis`; their existing CLIs and campaign
runbooks provide preparation, dry-run, submission, status and collection steps.
The generic stage contract can first be checked without training:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline --profile bridge_smoke_local \
  --start-at tokenize --stop-after summary --dry-run
```

Full training requires the original corpus/tokenizer release, not just the
195-file analysis bundle. Deriving fresh data does not reproduce the exact
saved observation bytes. Logical compute is `6*N_act*D_total`; physical GPU
hours come from telemetry and shared-prefix accounting, not that proxy.
The inventory replay reports the recorded costs. Optional exhaustive refitting
has a documented 50,687 core-hour reservation ceiling (not a runtime forecast).
No new training, inference or fitting jobs are part of repository cleanup.

For the separate four-architecture study, use [Stage 2 status](stage2_status.md),
its final configurations and accepted benchmark receipts. Do not mix
final-token results with the separately prepared compute-budget endpoints.

## Historical recovery

`submission_external_assets.json` records the earlier untracking pass and its
verified local archive. It is a recovery subset, not the complete paper bundle.
[The cleanup record](stage1_repository_cleanup.md) provides baseline commits,
retired-source recovery and verification status. All existing scientific
artifacts remain untouched by the current source cleanup.
