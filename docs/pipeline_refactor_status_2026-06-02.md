# Pipeline Refactor Status - 2026-06-02

Branch: `refactor-modular-pipeline-stages`

This branch shifted from H100 throughput tuning into a modular pipeline refactor.
It should now be treated as the working branch for pipeline architecture,
stage isolation, and end-to-end verifiability.

Merge-readiness smoke checklist:

```text
docs/pipeline_smoke_runbook.md
```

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
- Keeps Bridge training execution in `multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training`.
- Added tests for run planning, data manifest override, and bounded manifest
  generation.

### Checkpoint Conversion / Export

- Replaced the old placeholder with a real stage implementation.
- Supports:
  - `mode: manifest` for metadata/export manifests.
  - `mode: command` for future external conversion commands.
  - `mode: bridge_hf_export` for Bridge Megatron checkpoint to Hugging Face
    export.
- Writes per-run `checkpoint_export_manifest.json`.
- Writes aggregate `checkpoint_exports.json`.
- Requires `.training_complete` by default.
- Distinguishes:
  - `checkpoint_exported` when a checkpoint path exists.
  - `metadata_exported` when training completed but checkpoint saving was
    disabled or no checkpoint directory exists.
- Uses `multilingual_megatron.pipeline.backends.megatron_bridge.run_bridge_hf_export` as the repo-local Bridge export
  wrapper so this orchestration repo is not blocked by the current Bridge
  example script import mismatch.
- Added focused checkpoint export tests.

### Benchmarking

- Replaced placeholder stage wrapper with explicit `BenchmarkStage` and
  `BaselineEvalStage`.
- Added `bridge_artifacts` backend for smoke verification.
- Added `bridge_hf_lm_eval` backend for evaluating a Bridge HF export with
  lm-eval.
- Added `multilingual_megatron.pipeline.stages.benchmarking.tools.run_bridge_hf_lm_eval`.
- Supports a separate benchmark executor/profile env, used by the H100 smoke to
  run lm-eval in the `lm_eval` conda environment while training/conversion run
  in `bridge-train`.
- Records training completion, global step, token count, checkpoint-dir
  existence, and `eval_limit`.
- Writes `benchmarks/benchmark_summary.json` and per-run `metrics.json`.
- Added focused benchmark tests.

### Final Loss

- Implemented `final_loss` as a strict artifact-normalization stage.
- Extracts Megatron Bridge `lm loss`, skipped-iteration count, and NaN-iteration
  count from training logs.
- Falls back to trainer/result JSON where available.
- Writes per-run `final_loss.json` plus aggregate `final_losses.json`.
- Injects normalized final-loss fields back into `train_results.json`.
- Added focused final-loss tests.

### Baseline Eval

- Added baseline-eval command planning and artifact validation.
- Fixed the default lm-eval task path to `configs/lm_eval/lm_eval_tasks.txt`.
- Added focused baseline-eval tests.

### Analysis / Reporting

- Implemented `SummaryStage`.
- Reads training results, trainer state, final-loss artifacts, benchmark
  summaries, and optional baseline manifests.
- Writes normalized `summary.csv`, `gate.json`, and lineage manifest.
- Defaults the primary metric to `final_loss`.
- Added focused summary tests.

### Slurm / Runtime Fix

- `src/multilingual_megatron/pipeline/executor.py` now prepends
  `$CONDA_PREFIX/lib` to
  `LD_LIBRARY_PATH` after profile env exports.
- This fixed Megatron helper import failures caused by the system `libstdc++`
  shadowing the conda environment.

## End-to-End Verification Completed

Smoke config:

```text
configs/pipeline profile: bridge_h100_2step_checkpoint_eval_smoke
```

Smoke output root:

```text
/scratch/hpc-prf-merlin/shared_cache/tmp/mms_h100_2step_checkpoint_eval_smoke
```

Real H100 Slurm job:

```text
1774496 train
1774497 checkpoint_conversion
1774501 benchmark
```

Verified stages:

- sample
- tokenize
- audit
- train
- checkpoint_conversion
- final_loss
- benchmark
- summary

Training details:

- One H100.
- Real Megatron Bridge training.
- 2 optimizer steps.
- `global_batch_size=4`.
- `micro_batch_size=1`.
- `global_step=2`.
- `num_input_tokens_seen=1024`.
- Final logged loss: `1.032485E+01`.
- Skipped iterations: `0`.
- NaN iterations: `0`.
- Real Megatron checkpoint saving enabled with MCore async checkpointing.
- Bridge HF export completed.
- lm-eval completed one `belebele_arb_Arab` item with `eval_limit=1`.

Verified artifacts:

```text
sampled/manifest.json
tokenized_megatron/megatron_data_manifest.json
audit/tokenization_audit.json
runs/dense_gpt_tiny_ckpt_eval_2step/megatron_data_manifest.training_subset.json
runs/dense_gpt_tiny_ckpt_eval_2step/train_results.json
runs/dense_gpt_tiny_ckpt_eval_2step/trainer_state.json
runs/dense_gpt_tiny_ckpt_eval_2step/.training_complete
runs/dense_gpt_tiny_ckpt_eval_2step/training_run_manifest.json
runs/dense_gpt_tiny_ckpt_eval_2step/checkpoints/iter_0000002/run_config.yaml
checkpoint_exports/checkpoint_exports.json
checkpoint_exports/dense_gpt_tiny_ckpt_eval_2step/checkpoint_export_manifest.json
checkpoint_exports/dense_gpt_tiny_ckpt_eval_2step/hf/config.json
checkpoint_exports/dense_gpt_tiny_ckpt_eval_2step/hf/model.safetensors
final_loss/final_losses.json
final_loss/dense_gpt_tiny_ckpt_eval_2step/final_loss.json
benchmarks/benchmark_summary.json
benchmarks/dense_gpt_tiny_ckpt_eval_2step/metrics.json
summary.csv
gate.json
```

Current verification commands:

```bash
PYTHONPATH=src:. python -m unittest discover -s tests
PYTHONPATH=src:. python -m multilingual_megatron.pipeline.config_validator --config configs/pipeline
PYTHONPATH=src:. python -m compileall src tests scripts
PYTHONPATH=src:. python -m multilingual_megatron.pipeline --help
git diff --check
```

Latest result:

- 35 unit tests pass.
- Compileall passes.
- Pipeline CLI help loads successfully.
- Pipeline config validator passes.

## Known Limitations

### Benchmark Environment

`bridge_hf_lm_eval` requires an lm-eval environment with task dependencies.
The maintained H100 smoke uses the `lm_eval` conda environment for the
benchmark stage. The `bridge-train` environment is still used for training and
Bridge conversion.

### Bridge Export Shape

The tiny H100 smoke trains a Llama-compatible GPT provider shape because Bridge
HF export through `LlamaBridge` expects RoPE, RMSNorm, SwiGLU, and no linear
biases. Generic `vanilla_gpt_pretrain_config` checkpoints with learned absolute
position embeddings and bias terms do not export cleanly as Llama.

### Sampling

Sampling was integrated earlier, but it should still be reviewed against the
data-prep branch and the high-quality mixture path. The desired final shape is
a dedicated sampling module that supports:

- FineWeb-only sampling.
- Two-stage high-quality mixture sampling.
- Auditable per-language manifests.
- Slurm and local execution.

## Recommended Next Steps

1. Keep `bridge_h100_2step_checkpoint_eval_smoke` as the maintained
   train-checkpoint-export-eval-summary smoke profile.
2. Use `docs/pipeline_smoke_runbook.md` as the review/merge acceptance
   checklist.
3. Add more robust Bridge HF export coverage for the non-Llama architecture
   recipes once their bridge mappings are confirmed.
4. Keep `bridge_artifacts` as the cheap smoke/CI backend and use
   `bridge_hf_lm_eval` for real checkpoint evaluation.
5. Continue reviewing sampling against the data-prep branch and high-quality
   mixture path.
6. Continue H100 throughput work on a separate branch based on this refactor.
