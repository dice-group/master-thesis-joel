# Pipeline Refactor Status - 2026-06-02

Branch: `refactor-modular-pipeline-stages`

This branch shifted from H100 throughput tuning into a modular pipeline refactor.
It should now be treated as the working branch for pipeline architecture,
stage isolation, and end-to-end verifiability.

## Goal

Keep each pipeline stage as a small, testable module with explicit config
resolution, planning, execution, and artifact verification. The pipeline should
work both locally and through Slurm without hard-coded cluster paths in Python.

Target stage layout:

1. sampling
2. tokenizer training
3. tokenization
4. audit
5. training
6. checkpoint conversion/export
7. final loss
8. benchmarking
9. analysis/reporting

## Finished In This Branch

### Tokenizer Training

- Split tokenizer training into a dedicated stage module.
- Added explicit tokenizer-training config handling.
- Supports local and Slurm-oriented execution patterns.
- Added focused unit tests.

### Tokenization

- Refactored tokenization into a dedicated stage module.
- Added configurable Megatron GPT tokenization planning.
- Supports distributed tokenization planning and merged Megatron manifests.
- Added tests for rank planning and manifest merging.

### Audit

- Added a dedicated audit config module.
- Implemented Megatron GPT manifest audit.
- Validates tokenizer groups, prefix entries, aggregate counts, and optional
  `.bin`/`.idx` prefix files.
- Writes `audit/tokenization_audit.json`.
- Added tests for successful audits, missing prefix failures, and grouped
  tokenizer manifests.

### Training

- Moved training planning into `training/planner.py`.
- Added dedicated training config handling.
- Added support for bounded Megatron data manifests for small real smoke runs.
- Added run-level data manifest override support.
- Keeps Bridge training execution in `pipeline_tools/run_megatron_bridge_training.py`.
- Added tests for run planning, data manifest override, and bounded manifest
  generation.

### Checkpoint Conversion / Export

- Replaced the old placeholder with a real stage implementation.
- Supports:
  - `mode: manifest` for metadata/export manifests.
  - `mode: command` for future external conversion commands.
- Writes per-run `checkpoint_export_manifest.json`.
- Writes aggregate `checkpoint_exports.json`.
- Requires `.training_complete` by default.
- Distinguishes:
  - `checkpoint_exported` when a checkpoint path exists.
  - `metadata_exported` when training completed but checkpoint saving was
    disabled or no checkpoint directory exists.
- Added focused checkpoint export tests.

### Benchmarking

- Replaced placeholder stage wrapper with explicit `BenchmarkStage` and
  `BaselineEvalStage`.
- Added `bridge_artifacts` backend for smoke verification.
- Records training completion, global step, token count, checkpoint-dir
  existence, and `eval_limit`.
- Writes `benchmarks/benchmark_summary.json` and per-run `metrics.json`.
- Added focused benchmark tests.

### Slurm / Runtime Fix

- `pipeline/executor.py` now prepends `$CONDA_PREFIX/lib` to
  `LD_LIBRARY_PATH` after profile env exports.
- This fixed Megatron helper import failures caused by the system `libstdc++`
  shadowing the conda environment.

## End-to-End Verification Completed

Smoke config:

```text
/scratch/hpc-prf-merlin/shared_cache/tmp/mms_e2e_h100_10step_bounded_config.json
```

Smoke output root:

```text
/scratch/hpc-prf-merlin/shared_cache/tmp/mms_e2e_h100_10step_bounded_bounded
```

Real H100 Slurm job:

```text
1758754
```

Verified stages:

- sample
- tokenize
- audit
- train
- checkpoint_conversion
- benchmark

Training details:

- One H100.
- Real Megatron Bridge training.
- 10 optimizer steps.
- `global_batch_size=4`.
- `micro_batch_size=1`.
- `global_step=10`.
- `num_input_tokens_seen=5120`.
- Final logged loss: `9.039284E+00`.
- Skipped iterations: `0`.
- NaN iterations: `0`.

Verified artifacts:

```text
sampled/manifest.json
tokenized_megatron/megatron_data_manifest.json
audit/tokenization_audit.json
runs/dense_gpt_tiny_trainonly_no_ckpt/megatron_data_manifest.training_subset.json
runs/dense_gpt_tiny_trainonly_no_ckpt/train_results.json
runs/dense_gpt_tiny_trainonly_no_ckpt/trainer_state.json
runs/dense_gpt_tiny_trainonly_no_ckpt/.training_complete
runs/dense_gpt_tiny_trainonly_no_ckpt/training_run_manifest.json
checkpoint_exports/checkpoint_exports.json
checkpoint_exports/dense_gpt_tiny_trainonly_no_ckpt/checkpoint_export_manifest.json
benchmarks/benchmark_summary.json
benchmarks/dense_gpt_tiny_trainonly_no_ckpt/metrics.json
```

Current verification commands:

```bash
python -m unittest discover -s tests
python -m compileall pipeline src tests pipeline_tools
python -m pipeline.run --help
```

Latest result:

- 30 unit tests pass.
- Compileall passes.
- Pipeline CLI help loads successfully.

## Known Limitations

### Checkpoint Saving

The H100 smoke disables real Megatron checkpoint saving because the current
environment has an incompatible `nvidia-resiliency-ext` checkpoint-save path.
The pipeline records this correctly as `metadata_exported`.

Before requiring real checkpoint export, fix or pin `nvidia-resiliency-ext` and
rerun a smoke with checkpoint saving enabled.

### External Benchmarking

The current benchmark backend verifies Bridge training artifacts. It does not
run external lm-eval yet because this checkout does not currently provide a
stable eval shell entrypoint.

Next implementation step:

- Add a dedicated external evaluation backend once the repo has a stable
  lm-eval or Bridge checkpoint evaluation command.
- Keep `bridge_artifacts` as the cheap smoke/CI backend.

### Final Loss

The `final_loss` stage still needs a clean implementation. It should probably
read train/eval logs or trainer states and write a normalized per-run loss
table for downstream reports.

### Analysis / Reporting

The analysis/report stage still needs the same treatment as the completed
stages:

- explicit config
- input artifact validation
- deterministic output paths
- focused unit tests
- one integration smoke

### Sampling

Sampling was integrated earlier, but it should still be reviewed against the
data-prep branch and the high-quality mixture path. The desired final shape is
a dedicated sampling module that supports:

- FineWeb-only sampling.
- Two-stage high-quality mixture sampling.
- Auditable per-language manifests.
- Slurm and local execution.

## Recommended Next Steps

1. Commit this branch as the pipeline refactor branch.
2. Promote the temporary 10-step H100 smoke profile into a maintained smoke
   profile if it should be reused.
3. Implement `final_loss` as a strict artifact-normalization stage.
4. Implement analysis/reporting with tests.
5. Add a real external benchmark backend when checkpoint saving and eval
   entrypoints are stable.
6. Repair the checkpoint-save environment and rerun the smoke with real
   checkpoint writing enabled.
7. Continue H100 throughput work on a separate branch based on this refactor.

