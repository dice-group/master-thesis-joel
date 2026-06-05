# A40 A/B Ladder Submission Plan

Status: `2026-06-04`

This runbook prepares the proposal Stage-1 A/B subset on A40:

- ladders: `thesis_a`, `thesis_b`
- expert counts: `E={1,4,16,32}` using the optimized Switch-style Top-1 MoE recipe
- language counts: `K={1,16,50,200}`
- data horizons: `8B` tokens for A, `16B` tokens for B
- tokenizer: shared `thesis_fw2_k200_64k`
- sampling: alpha-smoothed FineWeb2 profiles with `alpha=0.3`

The workflow is calibration-first and locked-run second. Calibration/profiling
uses the existing fixture data path. Production uses K-specific FineWeb2
sample/tokenize artifacts only after those manifests exist.

## Data Prep

Build the shared K200 tokenizer first:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile thesis_fw2_k200_tokenizer_64k_manifest \
  --start-at sample \
  --stop-after tokenizer_train \
  --submit-chain
```

After the tokenizer stage is complete, submit the K-specific sample/tokenize
chains:

```bash
for profile in \
  thesis_fw2_k001_sample_tokenize \
  thesis_fw2_k016_sample_tokenize \
  thesis_fw2_k050_sample_tokenize \
  thesis_fw2_k200_sample_tokenize
do
  PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
    --config configs/pipeline \
    --profile "${profile}" \
    --start-at sample \
    --stop-after summary \
    --submit-chain
done
```

Production training must not be submitted until these files exist:

```text
outputs/pipeline_runs/thesis_fw2_k001_sample_tokenize/tokenized_megatron/megatron_data_manifest.json
outputs/pipeline_runs/thesis_fw2_k016_sample_tokenize/tokenized_megatron/megatron_data_manifest.json
outputs/pipeline_runs/thesis_fw2_k050_sample_tokenize/tokenized_megatron/megatron_data_manifest.json
outputs/pipeline_runs/thesis_fw2_k200_sample_tokenize/tokenized_megatron/megatron_data_manifest.json
```

## Hardware Calibration

Run the A/B calibration sweep on fixture data:

```bash
export A40_AB_CAL_ROOT="outputs/pipeline_runs/a40_ab_ladder_calibration_$(date +%Y%m%d)"

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
  --output-root "${A40_AB_CAL_ROOT}" \
  --stage a40_ab_ladder_mbs_autocalibrate \
  --max-gpus 2 \
  --parallelism 8 \
  --force
```

Review:

```text
${A40_AB_CAL_ROOT}/analysis/batch_autotune_selection.csv
${A40_AB_CAL_ROOT}/analysis/promotion_report.md
```

The selector prefers the largest stable GBS/MBS pair within 2% of best
throughput, below `43GB` reserved memory when possible. This preserves about
10% A40 memory headroom.

## Real-Data Profile50 Sweep

Use this before long production submission when the goal is to measure the
real K-specific A/B ladder efficiency and collect Nsight bottleneck evidence.
This stage keeps calibration probes clean, then profiles only the selected
fixed 50-step run.

Preflight:

```bash
export NSYS_BIN=/opt/software/opt/openmpi/cuda-12.6/bin/nsys
"${NSYS_BIN}" --version
```

The matrix runner fails before submission when `nsys` is not resolvable through
`launch.nsys_bin`, `NSYS_BIN`, or `PATH`.

Run the real-data profiled sweep:

```bash
for k in 001 016 050 200
do
  PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
    --config configs/pipeline \
    --base-profile "thesis_fw2_k${k}_a40_ladder_train" \
    --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
    --output-root "outputs/pipeline_runs/a40_ab_ladder_k${k}_profile50_$(date +%Y%m%d)" \
    --stage a40_ab_ladder_realdata_calibrated_profile_50 \
    --max-gpus 2 \
    --parallelism 2 \
    --force
done
```

Review:

```text
outputs/pipeline_runs/a40_ab_ladder_k*/analysis/a40_ab_ladder_profile_summary.csv
outputs/pipeline_runs/a40_ab_ladder_k*/analysis/all_probe_results.csv
```

The profile summary reports selected GBS/MBS, MFU, tokens/s, memory, estimated
wall/GPU hours for the configured A/B budgets, Nsight trace paths, kernel phase
shares, and coarse recommendations.

## Locked Production

For each K profile, promote the selected A/B hardware rows into production
configs. The production configs still enable train-stage `training.calibration`
with the same GBS/MBS boundary pairs. This means each long run begins with
short calibration probes, writes `training_calibration.json`, then trains with
the selected fixed GBS/MBS.

```bash
for k in 001 016 050 200
do
  PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
    --config configs/pipeline \
    --base-profile "thesis_fw2_k${k}_a40_ladder_train" \
    --matrix configs/scaling/thesis_switch_moe_scaling_law_a40.yaml \
    --output-root "${A40_AB_CAL_ROOT}" \
    --stage a40_ab_ladder_mbs_autocalibrate \
    --max-gpus 2 \
    --promote-selected \
    --promotion-stage a40_ab_ladder_locked_production \
    --promotion-output-root "outputs/pipeline_runs/a40_ab_ladder_k${k}_production_$(date +%Y%m%d)" \
    --submit-only \
    --force \
    --parallelism 8
done
```

Each promoted production manifest is written under:

```text
outputs/pipeline_runs/a40_ab_ladder_k*/analysis/a40_ab_ladder_locked_production_selected_production_runs.csv
```
