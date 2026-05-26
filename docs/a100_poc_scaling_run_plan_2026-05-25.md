# A100 POC Scaling Run Plan - 2026-05-25

Scope: one-day proof-of-concept scaling-law run on Noctua2 A100 nodes, using
the optimized thesis Switch/SwiGLU A/B rows before expanding to the full thesis
matrix.

## Locked POC Grid

Run only ladders A and B, expert counts E1/E4/E16, and language counts
K={1,16,50,200}. This keeps the POC compute-clean and avoids the currently
systems-limited E32 rows.

| axis | values |
| --- | --- |
| ladders | A, B |
| experts | E1 dense, E4 MoE, E16 MoE |
| language counts | K001, K016, K050, K200 |
| runs | 2 x 3 x 4 = 24 |

Token budgets follow the proposal templates:

| ladder | token budget per run | runs | total tokens |
| --- | ---: | ---: | ---: |
| A | 8B | 12 | 96B |
| B | 16B | 12 | 192B |
| total | - | 24 | 288B |

## Promoted Training Configs

These are the configs encoded in matrix stage
`poc_ab_e1_e4_e16_full_budget`.

| row | TP/PP/CP/EP/ETP | MBS | GBS | budget | MFU | throughput | safe runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A/E1 | 1/1/1/1/1 | 16 | 128 | 8B | 37.64% | 1.145M tok/s | ~2.4h |
| A/E4 | 1/1/1/1/1 | 16 | 256 | 8B | 30.71% | 0.934M tok/s | ~3.0h |
| A/E16 | 1/1/1/1/1 | 32 | 512 | 8B | 31.42% | 0.956M tok/s | ~2.9h |
| B/E1 | 1/1/1/1/1 | 16 | 256 | 16B | 45.19% | 0.587M tok/s | ~9.5h |
| B/E4 | 1/1/1/1/1 | 16 | 256 | 16B | 35.49% | 0.461M tok/s | ~12.1h |
| B/E16 | 1/1/1/1/1 | 18 | 576 | 16B | 35.18% | 0.460M tok/s | ~12.1h |

With 10 available 4xA100 nodes, the 24-run grid is about 168 node-hours, or
roughly 18-22 hours wall-clock after scheduling, checkpointing, eval, and data
pipeline overhead.

## POC Analysis Points

Expected final-loss data points: 24.

Recommended checkpoint/readout points:

```text
A: 0.5B, 1B, 2B, 4B, 8B
B: 0.5B, 1B, 2B, 4B, 8B, 16B
```

This yields 132 checkpoint-level loss points if all readouts are available:

```text
12 A runs x 5 points + 12 B runs x 6 points = 132
```

Primary POC plots:

- validation loss vs training tokens
- final loss vs language count
- final loss vs expert count
- dense vs MoE loss at fixed ladder and K
- A vs B model-size scaling at fixed E and K
- loss per GPU-hour and MFU/throughput by row

## Submission Preparation

The reusable matrix stage is:

```text
poc_ab_e1_e4_e16_full_budget
```

Use the GPU real-data base profiles, not the CPU sample/tokenize profiles:

```text
thesis_fw2_k001_realdata_train
thesis_fw2_k016_realdata_train
thesis_fw2_k050_realdata_train
thesis_fw2_k200_realdata_train
```

All POC Slurm jobs exclude unstable nodes:

```text
--exclude=n2gpu1204,n2gpu1208,n2gpu1228
```

The full POC stage saves checkpoints and runs validation every roughly 0.5B
tokens. This produces checkpoints/readouts at:

```text
A: 0.5B, 1B, 2B, 4B, 8B
B: 0.5B, 1B, 2B, 4B, 8B, 16B
```

First run the two smoke stages:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile thesis_fw2_k001_realdata_train \
  --matrix configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_poc_smoke_k001_a_e4_20260526 \
  --stage poc_realdata_smoke_a_e4_100 \
  --max-gpus 4 \
  --parallelism 1 \
  --dry-run

python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile thesis_fw2_k200_realdata_train \
  --matrix configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_poc_smoke_k200_b_e16_20260526 \
  --stage poc_realdata_smoke_b_e16_100 \
  --max-gpus 4 \
  --parallelism 1 \
  --dry-run
```

Run the same stage once per language-count data profile, with separate output
roots:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile thesis_fw2_k001_realdata_train \
  --matrix configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_poc_ab_k001_20260526 \
  --stage poc_ab_e1_e4_e16_full_budget \
  --max-gpus 4 \
  --parallelism 3 \
  --dry-run

python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile thesis_fw2_k016_realdata_train \
  --matrix configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_poc_ab_k016_20260526 \
  --stage poc_ab_e1_e4_e16_full_budget \
  --max-gpus 4 \
  --parallelism 3 \
  --dry-run

python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile thesis_fw2_k050_realdata_train \
  --matrix configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_poc_ab_k050_20260526 \
  --stage poc_ab_e1_e4_e16_full_budget \
  --max-gpus 4 \
  --parallelism 2 \
  --dry-run

python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile thesis_fw2_k200_realdata_train \
  --matrix configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_poc_ab_k200_20260526 \
  --stage poc_ab_e1_e4_e16_full_budget \
  --max-gpus 4 \
  --parallelism 2 \
  --dry-run
```

The suggested parallelism split is 3+3+2+2 so all four language-count waves can
run concurrently while using at most 10 nodes. If more nodes are available, the
parallelism can be increased because each row is an independent 4xA100 job.
Remove `--dry-run` only after the smoke rows pass.

## Follow-Up VRAM Headroom

Some smaller ladder cells, especially A-tier dense or low-expert rows, may show
low A100 40GB memory usage while still sustaining good GPU utilization and power
draw. This is expected for the POC because the ladder configs are kept fixed and
comparable instead of filling memory on every row.

For a later systems pass, revisit rows with large VRAM headroom and test larger
micro-batch sizes while keeping the effective token budget, global batch/LR
policy, validation cadence, and checkpoint milestones equivalent.

## Required Before Submission

- Confirm each K profile points to the intended `megatron_data_manifest.json`.
- Confirm each manifest records the tokenizer model path and vocab size.
- Run dry-runs for all four K profiles and inspect the generated
  `scaling_config.json` files.
- Verify Slurm row count: each K profile should generate 6 jobs, for 24 total.
- Start with the 3+3+2+2 parallelism split unless fewer than 10 nodes are free.
