# A40 MoE MFU Runbook

This runbook drives the aggressive MoE-only A40 campaign for massively
multilingual pretraining architecture comparison. It uses the A40 profile
`bridge_arch_fair_t15_a40_mfu` and the MoE-only matrix
`configs/scaling/a40_moe_mfu_matrix.yaml`.

The promotion target is `mean_mfu_pct_of_peak >= 40.0` using `149.7` BF16
TFLOP/s/GPU as the A40 peak denominator.

## Scope

The live campaign excludes dense, Gemma, and Nemotron baselines. It only runs:

- `generic_moe`
- `qwen3_30b_a3b_moe`
- `qwen3_235b_a22b_moe`
- `kimi_k25_mla_moe`
- `deepseek_v3_mla_moe_mtp`
- `glm45_air_moe`

Current PC2 A40 nodes expose `gpu:a40:3`, so the MoE matrix sets
`max_gpus_per_node: 2`. Four-GPU rows are planned as two nodes with two GPUs
each. This preserves valid EP4 and TP2+EP2 layouts without relying on a
four-GPU A40 node.

## Preflight

Use one output root for the full campaign:

```bash
export A40_MOE_ROOT=outputs/pipeline_runs/a40_moe_mfu_live1
```

Snapshot cluster state before submitting jobs:

```bash
pc2status
sinfo -p gpu_a40 -o '%P %D %t %G %m %c'
squeue -u "$USER" -o '%.18i %.9P %.35j %.8T %.10M %.6D %R'
```

Validate row construction without submitting jobs:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root "$A40_MOE_ROOT" \
  --stage a40_moe_launch_diag \
  --max-gpus 4 \
  --dry-run \
  --force
```

## Stage Commands

Run launch diagnostics first. Stop immediately on failures and fix environment,
recipe, tokenizer, NCCL, or metrics collection blockers before wider sweeps.

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root "$A40_MOE_ROOT" \
  --stage a40_moe_launch_diag \
  --max-gpus 4 \
  --parallelism 6 \
  --stop-on-failure
```

Run the shape gate to identify the largest passing scale per family:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root "$A40_MOE_ROOT" \
  --stage a40_moe_shape_gate \
  --max-gpus 4 \
  --parallelism 6
```

Run the MFU ladder to tune useful work per optimizer step:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root "$A40_MOE_ROOT" \
  --stage a40_moe_mfu_ladder \
  --max-gpus 4 \
  --parallelism 4
```

Run sparse communication focus probes:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root "$A40_MOE_ROOT" \
  --stage a40_moe_sparse_focus \
  --max-gpus 4 \
  --parallelism 4
```

Run confirmation only after the report identifies the best row per family:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root "$A40_MOE_ROOT" \
  --stage a40_moe_confirm \
  --max-gpus 4 \
  --parallelism 3
```

Rerun transient failures with:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root "$A40_MOE_ROOT" \
  --stage <stage> \
  --max-gpus 4 \
  --parallelism 3 \
  --rerun-status failed,no_metrics
```

## Reporting And Promotion

After each stage, inspect:

```text
$A40_MOE_ROOT/analysis/promotion_report.md
$A40_MOE_ROOT/analysis/all_probe_results.csv
$A40_MOE_ROOT/analysis/gpu_scaling_matrix.csv
$A40_MOE_ROOT/analysis/training_time_estimates.csv
```

Promotion bands:

- `promote`: `mean_mfu_pct_of_peak >= 40.0`
- `near`: `37.0 <= mean_mfu_pct_of_peak < 40.0`
- `tune`: `30.0 <= mean_mfu_pct_of_peak < 37.0`
- `research`: `mean_mfu_pct_of_peak < 30.0`

Always report MFU with tokens/sec, GPU count, scale, TP/EP/DP, global batch,
micro batch, sequence length, and status. Prefer the lowest estimated 12B
GPU-hours when two rows have comparable MFU.

## Optimization Stop Rules

Stop basic tuning for a family after two consecutive stages improve best MFU by
less than two points and tokens/sec by less than five percent.

If the family is still below 30% MFU, increase active compute before more
communication tuning: try the next passing scale or the 8192-token sparse focus
variant if memory allows.

If the family is between 30% and 37% MFU, tune EP/TP layout and batch shape:
EP2 vs EP4, TP2+EP2 for MLA-heavy families, MBS 1 vs 2, and GBS 128 vs 256.

If the family is between 37% and 40% MFU, confirm with longer runs and lower
logging overhead before changing architecture.

Once a family reaches at least 40% MFU, freeze that row as its A40 baseline and
repeat one confirmation run for stability.
