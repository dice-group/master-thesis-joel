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

- multilingual sampling/tokenization/evaluation scaffolding from `moe-study`
- Megatron Bridge as the training engine
- first-class profiles for local H100 smoke runs and later cluster runs

## Layout

```text
external/Megatron-Bridge/          # submodule: training framework
data_prep/merlin_data_prep/        # submodule: scalable tokenization helpers
scripts/eval/latest_checkpoint/lm-evaluation-harness/
configs/pipeline/                  # pipeline defaults and profiles
pipeline/                          # orchestration
pipeline_tools/                    # stage helpers and wrappers
sample_data/fixtures/              # tiny multilingual smoke data
envs/                              # environment specs
```

## First Smoke

Initialize submodules:

```bash
git submodule update --init --recursive
```

Run a dry-run:

```bash
python -m pipeline.run \
  --config configs/pipeline \
  --profile bridge_smoke_local \
  --start-at tokenize \
  --stop-after summary \
  --dry-run
```

Run the local H100 smoke:

```bash
python -m pipeline.run \
  --config configs/pipeline \
  --profile bridge_smoke_local \
  --start-at tokenize \
  --stop-after summary
```

On this workstation, `uv run` inside `external/Megatron-Bridge` currently fails
while building `nvidia-resiliency-ext` if CUPTI headers/libraries are not on the
system path. The tokenization stage has already been validated with the active
Python environment; the training stage should be run from a CUDA/NeMo/cluster
environment where Bridge dependencies can build or are preinstalled.

## Current Status

This is a first integration pass. The copied pipeline is intentionally broader
than the currently validated Megatron Bridge path. The active new path is:

```text
fixture JSONL -> Megatron GPT bin/idx -> Bridge recipe training -> summary
```

Next refinements should focus on real FineWeb2 sampling, tokenization audits for
Megatron prefixes, cluster Slurm profiles, and multilingual benchmark execution
against exported checkpoints.
