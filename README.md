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

## Layout

```text
external/Megatron-Bridge/          # submodule: training framework
external/lm-evaluation-harness/
external/research/master_thesis/   # submodule: thesis materials
external/research/research-vault/  # submodule: durable research notes
configs/pipeline/                  # pipeline defaults and profiles
src/multilingual_megatron/pipeline/ # stage implementations, tokenization, and registry
outputs/sample_data/fixtures/      # tiny multilingual smoke data
envs/                              # environment specs
```

## Pipeline Overview

The pipeline is a profile-driven sequence. Profiles in `configs/pipeline/`
select data sources, tokenizer settings, Bridge recipes, executors, benchmark
tasks, and output locations. Each stage writes explicit artifacts under
`outputs/pipeline_runs/<profile>/` so later stages can consume manifests rather
than infer state from loose files.

```mermaid
flowchart LR
  subgraph cfg["Configuration"]
    direction TB
    profiles["profiles + defaults<br/>configs/pipeline"]
    langs["language sets<br/>configs/language_groupings"]
    inventory["source inventory<br/>configs/data_sources"]
  end

  subgraph srcs["Data Sources"]
    direction TB
    fineweb["FineWeb2 / HF datasets<br/>large multilingual corpora"]
    fixtures["fixture JSONL<br/>local smoke data"]
    blends["corpus blend specs<br/>source and domain policy"]
  end

  subgraph pipe["Modular Pipeline"]
    direction LR
    sample["sample<br/>balanced JSONL shards"]
    tokenizer["tokenizer_train<br/>optional tokenizer artifacts"]
    tokenize["tokenize<br/>Megatron GPT bin/idx prefixes"]
    audit["audit<br/>coverage and health checks"]
    train["train<br/>Bridge pretraining recipes"]
    convert["checkpoint_conversion<br/>Bridge/HF exports"]
    loss["final_loss<br/>normalized loss metrics"]
    benchmark["benchmark<br/>artifact checks or lm-eval"]
    baseline["baseline_eval<br/>optional comparisons"]
    summary["summary<br/>report + gate + lineage"]
  end

  subgraph engines["External Engines"]
    direction TB
    datatrove["Datatrove / HF loading<br/>sampling large corpora"]
    megatronlm["Megatron-LM preprocess_data<br/>GPT bin/idx builder"]
    bridge["Megatron Bridge<br/>Megatron Core + recipes"]
    lmeval["lm-evaluation-harness<br/>multilingual benchmark tasks"]
  end

  subgraph artifacts["Key Artifacts"]
    direction TB
    shards["sampled shards<br/>sample manifests"]
    tok_manifest["megatron_data_manifest.json<br/>dataset_info.json"]
    train_results["checkpoints + logs<br/>train_results.json"]
    exports["checkpoint_exports.json<br/>HF export manifests"]
    metrics["benchmark_summary.json<br/>final-loss metrics"]
    report["summary.csv<br/>gate.json"]
  end

  profiles --> sample
  langs --> sample
  inventory --> sample
  fineweb -.-> sample
  fixtures -.-> sample
  blends -.-> sample
  datatrove -.-> sample

  sample --> shards
  shards --> tokenizer
  shards --> tokenize
  tokenizer --> tokenize
  megatronlm -.-> tokenize
  tokenize --> tok_manifest
  tok_manifest --> audit
  audit --> train
  bridge -.-> train
  train --> train_results
  train_results --> convert
  train_results --> loss
  convert --> exports
  exports --> benchmark
  lmeval -.-> benchmark
  loss --> metrics
  benchmark --> metrics
  metrics --> summary
  baseline --> summary
  summary --> report

  classDef config fill:#eaf2ff,stroke:#2563eb,color:#172554,stroke-width:1px
  classDef source fill:#ecfdf3,stroke:#16a34a,color:#052e16,stroke-width:1px
  classDef stage fill:#fff7ed,stroke:#f97316,color:#431407,stroke-width:1px
  classDef engine fill:#f5f0ff,stroke:#7c3aed,color:#2e1065,stroke-width:1px
  classDef artifact fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1px

  class profiles,langs,inventory config
  class fineweb,fixtures,blends source
  class sample,tokenizer,tokenize,audit,train,convert,loss,benchmark,baseline,summary stage
  class datatrove,megatronlm,bridge,lmeval engine
  class shards,tok_manifest,train_results,exports,metrics,report artifact
```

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

The maintained refactor path is stage-complete for the smoke pipeline:

```text
sample -> tokenizer_train -> tokenize -> audit -> train -> checkpoint_conversion
-> final_loss -> benchmark -> baseline_eval -> summary
```

The H100 smoke has verified Bridge training, checkpoint export to Hugging Face,
lm-eval benchmarking, final-loss extraction, and summary/gate generation. Next
cleanup work should remove or archive older experiment scaffolding and keep the
active repo surface centered on this modular pipeline.
