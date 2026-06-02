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
data_prep/merlin_data_prep/        # submodule: scalable tokenization helpers
external/lm-evaluation-harness/
external/research/master_thesis/   # submodule: thesis materials
external/research/research-vault/  # submodule: durable research notes
configs/pipeline/                  # pipeline defaults and profiles
src/multilingual_megatron/pipeline/ # stage implementations and registry
outputs/sample_data/fixtures/      # tiny multilingual smoke data
envs/                              # environment specs
```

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
