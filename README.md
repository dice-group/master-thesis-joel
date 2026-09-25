# Multilingual Megatron Study

Experiment orchestration for massively multilingual pretraining with Megatron
Bridge.

The goal is to compare modern pretraining approaches for massively multilingual
foundation models, scaling from small smoke tests toward 200-language and then
500+ language studies. This repo is no longer centered on LoRA-adapter
extension; it reuses the old multilingual pipeline shape while replacing the
training target with Megatron Bridge pretraining recipes and architecture
comparisons.

This repo combines:

- a modular multilingual sampling, tokenization, training, export, evaluation,
  and summary pipeline
- Megatron Bridge as the training engine
- maintained smoke profiles for local and Slurm/H100 validation

For a fresh clone, follow the concise
[new-machine onboarding guide](docs/onboarding.md).

## Layout

```text
external/Megatron-Bridge/          # submodule: training framework
external/lm-evaluation-harness/
external/research/research-vault/  # submodule: durable research notes
external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/ # current paper workstream
configs/pipeline/                  # pipeline defaults and profiles
configs/experiments/registry.json  # active, sealed, and archived experiment index
src/multilingual_megatron/contracts/ # neutral frozen scientific contracts
src/multilingual_megatron/pipeline/ # stage implementations, tokenization, and registry
result_analysis/                   # six topic-owned analysis modules and notebooks
outputs/sample_data/fixtures/      # tiny multilingual smoke data
envs/                              # environment specs
```

## Pipeline Overview

The pipeline is a profile-driven sequence. Profiles in `configs/pipeline/`
select data sources, tokenizer settings, Bridge recipes, executors, benchmark
tasks, and output locations. Each stage writes explicit artifacts under
`outputs/pipeline_runs/<profile>/` so later stages can consume manifests rather
than infer state from loose files.

![Pipeline overview](docs/assets/pipeline-overview.svg)

| Stage | Role | Main artifacts |
| --- | --- | --- |
| `sample` | Materializes reproducible multilingual JSONL shards from fixture, corpus-blend, or FineWeb2-style source configs. | sampled shards, sample manifests, corpus/source audit files |
| `tokenizer_train` | Optionally trains or resolves tokenizer artifacts for one or more tokenizer variants. | tokenizer directories, `tokenizer_manifest.json` |
| `tokenize` | Converts sampled shards into Megatron GPT `bin/idx` prefixes owned by the in-repo tokenization stage. | `megatron_data_manifest.json`, `dataset_info.json`, `state.json` |
| `audit` | Checks tokenized manifests, language coverage, and tokenization health before training. | `audit/tokenization_audit.json` |
| `train` | Launches one or more Megatron Bridge pretraining recipes from the tokenized data manifest. | per-run checkpoints, logs, `train_results.json` |
| `checkpoint_conversion` | Optionally exports Bridge checkpoints to downstream formats such as Hugging Face. | per-run export manifests, `checkpoint_exports.json` |
| `final_loss` | Extracts comparable final-loss values from training artifacts. | final-loss metrics and summaries |
| `benchmark` | Runs cheap artifact summaries or real lm-eval jobs against exported checkpoints. | per-run benchmark metrics, `benchmark_summary.json` |
| `baseline_eval` | Optionally records or plans baseline model evaluations for comparison. | baseline cache and baseline result manifests |
| `summary` | Aggregates training, loss, benchmark, baseline, and lineage information into the final run report. | `summary.csv`, `gate.json`, lineage artifacts |

## Outputs and Logs

Each profile owns one `output_root`, usually
`outputs/pipeline_runs/<profile>/`. Stage artifacts stay directly under that
root so later stages can consume stable manifests:

```text
<output_root>/
  sampled/
  tokenizers/
  tokenized_megatron/
  audit/
  runs/<run_id>/
  checkpoint_exports/<run_id>/
  final_loss/<run_id>/
  benchmarks/<run_id>/
  summary.csv
  gate.json
  lineage/
  state/
```

Logs are invocation-scoped. Every CLI run writes to a unique attempt directory:

```text
<output_root>/logs/attempts/<attempt_id>/
  pipeline.log
  pipeline.jsonl
  summary.json
  stages/<stage>/
  stages/train/<run_id>/
```

Use unique `output_root` values for independent experiments, and unique
`training.runs[*].id` values for model variants launched in parallel. The
optional `--attempt-id` flag can label logs for a known run attempt, but it does
not isolate artifacts.

## First Smoke

Initialize submodules:

```bash
git submodule update --init --recursive
```

Run a dry-run:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_smoke_local \
  --start-at tokenize \
  --stop-after summary \
  --dry-run
```

Run the local fixture smoke:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_smoke_local \
  --start-at tokenize \
  --stop-after summary
```

Run the maintained H100 train-checkpoint-export-eval smoke when a real
end-to-end proof is needed:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_h100_2step_checkpoint_eval_smoke \
  --start-at tokenize \
  --stop-after summary
```

See `docs/pipeline_smoke_runbook.md` for the merge-readiness checklist and
expected artifacts.

After editable installation, the same CLI is available as:

```bash
mms-pipeline --config configs/pipeline --profile bridge_smoke_local --dry-run
```

## Current Status

The current Stage 1 paper workstream is
[`stage1_paper_naacl2027_scaling_laws`](external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/README.md).
Its [six topic-owned analysis modules](result_analysis/README.md) provide
separate CPU commands, notebooks and local hash-bound evidence. The older `stage1_paper/`
and `stage1_paper_scaling_law/` paths in historical version registers are absent
from the pulled thesis revision; they are not runnable current-paper paths.
See the [publication-readiness contract](docs/publication_readiness.md) for
claim and distribution boundaries. Stage 2 remains excluded from this paper.

The central Stage 2 status and production handoff index is
[`docs/stage2_status.md`](docs/stage2_status.md). It links the track-specific
contracts, receipts, and next gates.

The Stage 1 language-composition side study has separate canonical records for
the [sealed K12 selection](docs/language_composition_selection_decisions.md)
and the
[data, training, and authorization protocol](docs/stage1_language_composition_protocol.md).
The current long-smoke attempt is blocked on input-performance stability; it is
not production authorization.

The [experiment lifecycle](docs/experiment_lifecycle.md) defines what is
actively maintained, immutable scientific evidence, or retained historical
provenance. Its registry also selects the narrow maintained test surface for
each active experiment. The
[Stage 1 dataset and validation card](docs/stage1_dataset_validation_card.md)
states the sampling, independence, contamination, and claim boundaries used by
the analysis code.

The maintained refactor path is stage-complete for the smoke pipeline:

```text
sample -> tokenizer_train -> tokenize -> audit -> train -> checkpoint_conversion
-> final_loss -> benchmark -> baseline_eval -> summary
```

Historical H100 smoke receipts verify Bridge training, checkpoint export to
Hugging Face, lm-eval benchmarking, final-loss extraction, and summary/gate
generation for their recorded profile and runtime. They are not evidence of
current cluster health or production authorization. Active, sealed, and
retired experiment states are tracked by the experiment registry and curated
verification suites.
