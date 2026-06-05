# A40 A/B Ladder Submission Plan

Status: `2026-06-05`

This runbook launches the proposal A/B ladder subset on A40:

- ladders: `thesis_a` to `8B` tokens, `thesis_b` to `16B` tokens
- expert settings: true dense `E=1` plus Switch-MoE `E=4,16,32`
- language counts: `K={1,16,50,200}`
- tokenizer: shared `thesis_fw2_k200_64k`
- data: K-specific FineWeb2 sample/tokenize artifacts

## One-Command Workflow

Preflight checks data, tokenizer, Nsight, dense/MoE row expansion, and dense
override cleanliness:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_a40_ab_ladder_pipeline \
  --phase preflight \
  --max-gpus 2
```

Run the real-data 50-step profile/calibration gate for all K values:

```bash
RUN_LABEL="$(date +%Y%m%d_%H%M)"

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_a40_ab_ladder_pipeline \
  --phase profile50 \
  --run-label "${RUN_LABEL}" \
  --max-gpus 2 \
  --profile-parallelism 2 \
  --force
```

After profile50 finishes successfully, submit all 32 locked production jobs:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_a40_ab_ladder_pipeline \
  --phase submit-production \
  --run-label "${RUN_LABEL}" \
  --max-gpus 2 \
  --production-parallelism 8 \
  --force
```

For a command/config dry run:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_a40_ab_ladder_pipeline \
  --phase profile50 \
  --run-label dryrun \
  --max-gpus 2 \
  --profile-parallelism 1 \
  --dry-run
```

## What The Wrapper Does

`profile50` materializes 8 rows per K:

- `A/E1` dense on 1 GPU
- `A/E4,E16,E32` MoE on 1 GPU
- `B/E1` dense on 2 GPUs
- `B/E4,E16` MoE EP1 on 2 GPUs
- `B/E32` MoE EP2 on 2 GPUs

Each profile50 row runs train-stage calibration first, then one fixed 50-step
profiled run. The submit phase converts each row's
`training_calibration.json` into `analysis/batch_autotune_selection.csv`, then
uses the existing matrix promotion path to submit locked production configs.

Locked production runs use `--submit-chain` with:

```text
train -> cooldown_readout -> checkpoint_conversion -> final_loss -> summary
```

The production stage keeps train-stage calibration enabled, so every long run
records its tried MBS/GBS candidates and then trains with the selected fixed
batch shape.

## Cooldown Readouts

The `cooldown_readout` stage creates proposal-style cooled observations:

- A horizons: `0.5B, 1B, 2B, 4B, 8B`
- B horizons: `0.5B, 1B, 2B, 4B, 8B, 16B`
- cooldown tokens: `min(0.05 * D_i, 256M)`

Forks load the checkpoint with optimizer/RNG reset:

```text
checkpoint.finetune=true
checkpoint.load_optim=false
checkpoint.load_rng=false
checkpoint.load_main_params_from_ckpt=true
checkpoint.exit_on_missing_checkpoint=true
```

Readout outputs:

```text
cooldown_readouts/checkpoint_readout_plan.json
cooldown_readouts/cooldown_readout_manifest.json
cooldown_readouts/checkpoint_observations_for_fit.csv
```

## Required Prepared Data

Preflight requires:

```text
outputs/pipeline_runs/thesis_fw2_k200_tokenizer_64k_manifest/tokenizers/tokenizer_manifest.json
outputs/pipeline_runs/thesis_fw2_k001_sample_tokenize/tokenized_megatron/megatron_data_manifest.json
outputs/pipeline_runs/thesis_fw2_k016_sample_tokenize/tokenized_megatron/megatron_data_manifest.json
outputs/pipeline_runs/thesis_fw2_k050_sample_tokenize/tokenized_megatron/megatron_data_manifest.json
outputs/pipeline_runs/thesis_fw2_k200_sample_tokenize/tokenized_megatron/megatron_data_manifest.json
```

## Main Artifacts

Profile gate:

```text
outputs/pipeline_runs/a40_ab_ladder_k*/analysis/a40_ab_ladder_profile_summary.csv
outputs/pipeline_runs/a40_ab_ladder_k*/analysis/batch_autotune_selection.csv
```

Production submission:

```text
outputs/pipeline_runs/a40_ab_ladder_k*_production_*/analysis/a40_ab_ladder_locked_production_selected_production_runs.csv
outputs/pipeline_runs/a40_ab_ladder_k*_production_*/analysis/a40_ab_ladder_locked_production_selected_production_runs.json
```
