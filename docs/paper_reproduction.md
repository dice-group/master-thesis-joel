# Paper reproduction

Saved observations and coefficients support CPU analysis without repeating
pretraining. Retraining requires the original data and tokenizer manifests,
training engine and GPU resources. See [setup](onboarding.md) first.

## Model versions and inputs

The selected repetition-aware law is `RN12-stored-common-K` (12 shared
coefficients plus language-specific coefficients). The earlier
`RN14-stored-reuse` law has 14 shared coefficients. Composition-aware allocation
uses `M6-ND`; measured interaction and preservation analyses use the observations.
These results must retain their distinct model identities.

The older `configs/result_analysis/stage1_paper_v2.json` and
`configs/result_analysis/paper_reproduction.json` describe a 195-file replay
bundle for a prior RN14 paper revision. The corresponding
[claim map](../result_analysis/coverage.md) describes that pinned revision, not
complete reproduction of every later submission change.

The compact numerical package is documented in [the data guide](stage1_data_package.md).
Source code alone does not supply all its inputs. Verify the delivered manifest,
file checksums and revision before analysis. Raw corpus documents, checkpoints
and benchmark item scores are separate from this package.

## Analysis from saved data

The six [analysis modules](../result_analysis/README.md) accept a numerical package:

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m result_analysis.capacity_response \
  --data PATH_TO_PARQUETS --output NEW_OUTPUT_DIRECTORY
```

Substitute `scaling_law_fit`, `compute_allocation`, `language_preservation`,
`downstream_evaluations` or `routing_analysis` for the topic. Choose fresh output
directories; existing observations and results are not overwritten.

For an existing 195-file historical evidence bundle:

```bash
mms-reproduce-paper --inputs PATH_TO_EVIDENCE --output NEW_OUTPUT --mode smoke
mms-reproduce-paper --inputs PATH_TO_EVIDENCE --output ANOTHER_NEW_OUTPUT --mode full \
  --paper-assets PATH_TO_MATCHING_PAPER_ASSETS
```

These commands check the bundle's hashes and replay its pinned model revision.
They do not refit the selected RN12 law or regenerate every current manuscript
asset. Retained bootstrap outputs are not new bootstrap calculations.

## Selected-law and baseline reproduction

The delivered [selected-law package](../result_analysis/stage1_selected_law_v1/README.md)
contains the final RN12 coefficients, saved predictions, scoring inputs, fold
memberships and numerical certification records. Its `manifest.json` is the
complete file inventory with checksums. Together with the delivered JointMoE
archive it supports this CPU-only check from a source checkout:

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m \
  result_analysis.scaling_law_fit.submission_replay --output outputs/submission_replay
```

Choose a fresh output directory. This verifies file integrity, independently
evaluates the saved coefficients, and recomputes configuration-balanced RMSE
and weighted R² for the three primary holdouts and the larger-model evaluation.
It also replays the compact composition checks. No private campaign directories,
Git history, model checkpoints or training repositories are required. The older
`stage1_data_v1` fit tables remain RN14-era evidence; they are not relabeled RN12.

For development or new fitting with original campaign inputs:

- `configs/stage1_fit/final_coverage_ablation_20261011.json` specifies the final
  coverage-parameter ablation. The implementation is
  `multilingual_megatron.experiments.scaling.stage1_fit.paper_refit`.
- `result_analysis.scaling_law_fit.selected_law_replay` rescores the selected
  predictions and checks mixture transfer against the parent refit. It requires
  the parent and selected fit directories, including their saved coefficients
  and composition inputs.
- `result_analysis.scaling_law_fit.jointmoe_token_contrast` implements the
  total-token versus target-token JointMoE comparison. The saved comparison is
  under `result_analysis/stage1_jointmoe_token_contrast_v1/`.

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  result_analysis.scaling_law_fit.selected_law_replay \
  --parent PATH_TO_PARENT_REFIT --selected PATH_TO_SELECTED_REFIT --output NEW_OUTPUT
```

The [refitting protocol](stage1_full_paper_refit.md) specifies the earlier full
law panel, numerical procedures and input preparation. The
[coverage-exponent](stage1_coverage_exponents_protocol.md) and
[expert-coordinate](stage1_expert_transform_ablation.md) protocols document
the corresponding supplementary comparisons. Runtime profiles can reference
author-side source locations and must be supplied with matching inputs before
new fitting; merely installing the code does not restore them.

Replaying saved coefficients is distinct from optimizer refitting, functional-form
selection or independent validation. Preserve fold memberships, weights,
calibration, bounds and model identities when comparing results.

## Full experiment reproduction

| Step | Specification or entry point |
|---|---|
| Corpus and tokenizer | [Corpus strategy](multilingual_corpus_strategy.md), [dataset card](stage1_dataset_validation_card.md), data-source locks and language groupings in `configs/` |
| Main grid and learning rates | [Training protocol](stage1_cd_jointmoe_x1_production_protocol.md), `configs/scaling_law/multilingual_moe_ab_v2/` |
| Seed and composition comparisons | Seed-confirmation specs in the same directory; [composition protocol](stage1_language_composition_protocol.md) |
| Larger-model stress run | `configs/stage1/`, `experiments.scaling.stage1_l26_e32` |
| Observation release | `experiments.scaling.stage1_release.builder` |
| Benchmarks and routing | [Benchmark profiles](../configs/benchmarks/README.md), `experiments.scaling.stage1_benchmarking`, `experiments.scaling.stage1_routing_repair` |
| Fitting | `experiments.scaling.stage1_fit.paper_refit` and `configs/stage1_fit/` |

Prefix experiment modules with `multilingual_megatron` in Python commands.
Preserve realized training tokens per language, split assignments, tokenizer
identity, seed and shared-prefix/cooldown lineage. Language/checkpoint rows
are not independent training replicates. Historical sealed manifests require
their original source snapshots; new runs use new output directories.

## Submission source scope

The source distribution retains the reported Stage 1 experiment and analysis
paths, including their shared dependencies and scientific checks.

| Area | Decision and reason |
|---|---|
| Selected RN12 law, JointMoE comparison and delivered evidence | Keep coefficients, predictions, manifests and independent replay checks. |
| Baselines, coverage/expert ablations, ATLAS and M6-ND | Keep equations, numerical routines and tests used by refitting or supplementary comparisons. Older package names do not imply unused code. |
| Corpus, tokenizer, training, release, benchmarks and routing | Keep the implementations and contract tests needed to regenerate observations. |
| K12 migration and A–D workflow packages | Keep shared engines: composition preparation imports migration helpers, and production builds on the earlier training contracts. |
| Six analysis topics and their generators | Keep measured-response, allocation, preservation, benchmark and routing analyses and their upstream estimators. RN14 evidence retains its distinct identity. |
| Environment setup and smoke validation | Keep dependency installation, training preflight and one fixture smoke path. |
| Hardware throughput/topology sweeps | Omit the tuning package, dedicated tests and CLI entries; these do not generate the paper's scientific observations. |
| Model recipe registry | Keep dense and Switch-MoE recipes for A–D and L26. Omit generic architecture families, fair-tier recipes, thirteen throughput-only scales, the unused pilot recipe and their metadata helpers. Retained model geometry and builder calculations are unchanged. |
| Other model families | Omit Qwen, DeepSeek and Nemotron registration hooks and hybrid/sparse-layer routing support and fixtures. DeepEP remains a Stage 1 communication dependency. Historical `stage2` labels in the L26 provenance records refer to retained Stage 1 stress-test inputs. |
| Incident-specific receipt/queue repairs and loss backfill | Omit the scripts targeting completed historical runs. Retain ordinary execution and validation. |
| Old reviewer-bundle packaging | Omit the RN14 bundle builder, packaging config and templates. Historical numerical replay remains available as documented above. |
| Numerical recovery lab and CPU pilot timing report | Omit the standalone diagnostic launcher and timing report; retain numerical recovery routines used by fitting and certification checks. |

Tests follow the retained implementation: checks for omitted tools are removed,
while provenance redaction, configuration validation and scientific checks remain.
The CPU reviewer gate checks delivered evidence; broader tests additionally cover
the retained experiment code and may require the external inputs listed above.
