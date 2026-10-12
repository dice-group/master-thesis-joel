# Pipeline Smoke Runbook

These checks separate local pipeline validation from GPU training, checkpoint
export and benchmark execution.

## Cheap Acceptance Checks

Run from the repository root in the configured environment:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.devtools.run_test_suite core_pipeline
PYTHONPATH=src:. python -m multilingual_megatron.pipeline.config_validator --config configs/pipeline
git diff --check
```

Optional import/CLI sanity checks:

```bash
PYTHONPATH=src:. python -m compileall src tests scripts
PYTHONPATH=src:. python -m multilingual_megatron.pipeline --help
```

These checks do not prove GPU training, checkpoint export, or lm-eval. They
prove that stage planning, config validation, and artifact parsing contracts are
still internally consistent.

## Maintained End-to-End Smoke

After adapting cluster paths in a copied profile, this GPU-dependent smoke
checks training, checkpoint export and evaluation:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_h100_2step_checkpoint_eval_smoke \
  --start-at tokenize \
  --stop-after summary
```

Outputs are written beneath the profile's configured `output_root`.

Expected environment split:

- training and checkpoint conversion run in the Bridge training environment.
- benchmark runs in an `lm_eval` environment through the profile's benchmark
  executor override.
- `bridge_hf_lm_eval` requires the lm-eval task dependencies to be installed in
  that benchmark environment.

Expected proof artifacts:

- `runs/<run_id>/train_results.json`
- `runs/<run_id>/trainer_state.json`
- `runs/<run_id>/.training_complete`
- `checkpoint_exports/checkpoint_exports.json`
- `checkpoint_exports/<run_id>/checkpoint_export_manifest.json`
- `checkpoint_exports/<run_id>/hf/config.json`
- `checkpoint_exports/<run_id>/hf/model.safetensors`
- `final_loss/final_losses.json`
- `benchmarks/benchmark_summary.json`
- `summary.csv`
- `gate.json`

## Current Limits

- The real checkpoint-eval smoke is intentionally tiny: two optimizer steps and
  one lm-eval item.
- The smoke recipe uses a Llama-compatible GPT provider shape because the
  current Bridge HF export path maps cleanly through `LlamaBridge`.
- Generic GPT recipes with learned absolute positions or linear biases need
  separate Bridge export coverage before they should be used for real lm-eval.
