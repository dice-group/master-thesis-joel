# AGENTS.md - Multilingual Megatron Study

## Purpose

This repository is the orchestration layer for massively multilingual
pretraining experiments with Megatron Bridge.

It intentionally keeps experiment code separate from the upstream-oriented
Megatron Bridge fork:

- `external/Megatron-Bridge/` is the training engine submodule.
- `data_prep/merlin_data_prep/` is the scalable tokenization helper submodule.
- `pipeline/` and `pipeline_tools/` are copied/adapted from `moe-study`.

## Initial Direction

Reuse the proven multilingual pipeline shape from `moe-study`:

1. sample
2. tokenizer_extend
3. embedding_init
4. tokenize
5. audit
6. train
7. final_eval_loss
8. embedding_verify
9. benchmark
10. baseline_eval
11. summary
12. report

The main change is the training backend. This repo targets Megatron Bridge
pretraining recipes rather than LLaMA-Factory adapter training.

## Boundaries

- Do not edit `external/Megatron-Bridge/3rdparty/Megatron-LM/`.
- Prefer adding orchestration code in this repo over patching Bridge.
- Patch Bridge only when a change genuinely belongs in the reusable training
  framework.
- Keep cluster/account/local paths in profiles, not hard-coded in Python.
- Run `python -m pipeline.run`, not `python pipeline/run.py`.

## Current Smoke Profile

The first local smoke profile is:

```bash
python -m pipeline.run \
  --config configs/pipeline \
  --profile bridge_smoke_local \
  --start-at tokenize \
  --stop-after summary
```

It uses the four-language fixture under `sample_data/fixtures/`, converts it to
Megatron GPT `bin/idx` prefixes, and launches a tiny
`vanilla_gpt_pretrain_config` Bridge run.

## Repo-Specific Notes

- `tokenization.backend = "megatron_gpt"` writes
  `megatron_data_manifest.json`; the Bridge train wrapper consumes this file as
  `dataset.blend`.
- `training.backend = "megatron_bridge"` calls
  `pipeline_tools/run_megatron_bridge_training.py`, which executes
  `external/Megatron-Bridge/scripts/training/run_recipe.py`.
- The copied LLaMA-Factory profiles are legacy references until they are
  removed or translated.

