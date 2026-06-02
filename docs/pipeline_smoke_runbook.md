# Pipeline Smoke Runbook

This runbook is the merge-readiness checklist for the modular pipeline refactor.
It keeps the cheap local checks separate from the real H100 train/export/eval
smoke.

## Cheap Acceptance Checks

Run these before review or merge:

```bash
python -m unittest discover -s tests
python -m pipeline.config_validator --config configs/pipeline
git diff --check
```

Optional import/CLI sanity checks:

```bash
python -m compileall pipeline src tests pipeline_tools
python -m pipeline.run --help
```

These checks do not prove GPU training, checkpoint export, or lm-eval. They
prove that stage planning, config validation, and artifact parsing contracts are
still internally consistent.

## Maintained End-to-End Smoke

Use this profile when the refactor needs a real train-checkpoint-export-eval
proof:

```bash
python -m pipeline.run \
  --config configs/pipeline \
  --profile bridge_h100_2step_checkpoint_eval_smoke \
  --start-at tokenize \
  --stop-after summary
```

The profile writes to:

```text
/scratch/hpc-prf-merlin/shared_cache/tmp/mms_h100_2step_checkpoint_eval_smoke
```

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
