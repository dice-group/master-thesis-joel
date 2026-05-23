# A40 Architecture Transfer Preparation

Prepared from the useful parts of `origin/feature/a40-throughput-optimization`
and adapted to the current architecture-comparison harness.

## Ported Mechanisms

- Per-row Slurm flags from scaling matrices.
- `nsys` profiling fields in matrix `launch` blocks.
- Runtime environment export across multinode `srun`, including conda, CUDA,
  Python, and TRITON cache variables.
- Separate attention data parallelism (`dp`) and expert data parallelism
  (`edp`) so TP+EP MoE rows are represented correctly.
- Expert tensor parallelism (`etp`) metadata and Bridge override wiring.
- A40 MFU denominator and gate propagation into probe artifacts.
- Better failure classification for OOM, TRITON cache, DeepEP/NVSHMEM, and
  bad-node launch failures.

## Prepared Stages

Matrix: `configs/scaling/a40_arch_mfu_matrix.yaml`

Dry-run root used for validation:

```bash
outputs/pipeline_runs/a40_arch_transfer_prepare_dryrun
```

### `a40_transfer_dense_winners`

Transfers the best A40 dense recipes from the throughput branch:

- `dense_gpt`, 600M active, 6 GPUs, `mbs4/gbs192`, GAF enabled.
- `dense_gpt`, 600M active, 9 GPUs, `mbs4/gbs288`, GAF enabled.
- `qwen3_dense`, 600M active, 6 GPUs, `mbs2/gbs192`.
- `qwen3_dense`, 600M active, 9 GPUs, `mbs2/gbs288`.

### `a40_transfer_moe_fit`

Transfers the same optimization shape to sparse families conservatively:

- Qwen3 30B-A3B proxy: EP=1 replicated, CE fusion off, 3 GPUs.
- Qwen3 235B-A22B proxy: EP=3, all-to-all, 3 GPUs.
- Generic MoE: EP=2, distributed optimizer, 6 GPUs.
- Kimi MLA-MoE: TP=2, EP=2, 6 GPUs.
- DeepSeek MLA-MoE-MTP: TP=2, EP=2, 6 GPUs.
- GLM-4.5-Air MoE proxy: TP=2, EP=2, 6 GPUs.

### `a40_transfer_profile`

Prepared nsys profile rows:

- Dense GPT 600M active, 6 GPUs, `mbs4/gbs192`, GAF enabled.
- Qwen3 235B-A22B MoE 600M active, 6 GPUs, EP=3.

The profile output path uses `{row_root}/nsys`, rendered by the scaling driver.

## Validation

Completed:

```bash
python -m py_compile \
  pipeline_tools/run_bridge_scaling_matrix.py \
  pipeline/training.py \
  pipeline_tools/run_megatron_bridge_training.py

python -c "import yaml; yaml.safe_load(open('configs/scaling/a40_arch_mfu_matrix.yaml')); yaml.safe_load(open('configs/scaling/a40_moe_mfu_matrix.yaml')); print('yaml ok')"
```

Dry-run row counts:

- `a40_transfer_dense_winners`: 4 rows.
- `a40_transfer_moe_fit`: 6 rows.
- `a40_transfer_profile`: 2 rows.

No real jobs were submitted for these transfer stages yet.

## Discussion Points Before Scheduling

- Whether to run dense winners first as a calibration check, or jump directly to
  MoE/MLA fit rows.
- Whether nsys is available on the A40 nodes; prior PATH checks did not find it
  from the login environment.
- Whether to keep the MFU gate at 40% for dense-transfer rows and use 30% for
  MoE rows, or standardize the gate for this comparison phase.
- Whether Qwen3 30B-A3B should stay EP=1 for the next run or also get an EP=3
  communication comparison after the replicated baseline.
