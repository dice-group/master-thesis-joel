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

The retained fixture profile checks tokenization, audits, tiny dense/MoE training,
artifact-based benchmarking, and summaries. Planning requires no GPU:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_smoke_local \
  --start-at tokenize \
  --stop-after summary --dry-run
```

Remove `--dry-run` for the GPU-dependent execution in the complete training
environment. Outputs are written beneath the profile's configured `output_root`.
Temporary and Hugging Face cache paths use the local `outputs/.cache/` directory.

Expected proof artifacts:

- `runs/<run_id>/train_results.json`
- `runs/<run_id>/trainer_state.json`
- `runs/<run_id>/.training_complete`
- `benchmarks/benchmark_summary.json`
- `summary.csv`
- `gate.json`

## Current Limits

- The fixture runs only five optimizer steps and uses artifact-based benchmarks.
  It does not validate checkpoint export or external task scoring. Those require
  the experiment-specific checkpoint and benchmark profiles.
