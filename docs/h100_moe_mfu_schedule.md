# H100 MoE MFU Scheduling Notes

This schedule compares small-model MoE execution with expert parallelism disabled
(`EP=1`) against the existing one-node `EP=4` dispatcher-overlap run. The EP=1
rows replicate all experts on each H100 rank, so early small-model measurements
avoid expert-token all-to-all overhead and show how much MFU is available from
compute, optimizer, data, and ordinary DP synchronization alone.

## Active H100 Jobs

| purpose | train job | postprocess job | stage | variant | expected artifacts |
| --- | ---: | ---: | --- | --- | --- |
| EP=4 baseline, dispatcher overlap | 1712997 | 1712998 | `h100_qwen30_one_node_mfu` | `1b3_mbs4_gbs1024_overlap` | `throughput.csv`, `probe_result.json` |
| EP=1 small-model MFU | 1717174 | 1717178 | `h100_qwen30_ep1_replicated_mfu` | `300m_ep1_mbs32_gbs2048` | `throughput.csv`, `probe_result.json` |
| EP=1 600M-active MFU | 1717175 | 1717179 | `h100_qwen30_ep1_replicated_mfu` | `600m_ep1_mbs16_gbs2048` | `throughput.csv`, `probe_result.json` |
| EP=1 profiler attribution | 1717177 | 1717180 | `h100_qwen30_ep1_profile` | `600m_ep1_mbs8_gbs1024_torchprof` | `throughput.csv`, `torch_profile_summary.csv`, `probe_result.json` |

## Exact Scheduling Commands

Clean EP=1 300M run:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_h100_mfu \
  --matrix configs/scaling/h100_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/h100_moe_mfu_one_node \
  --stage h100_qwen30_ep1_replicated_mfu \
  --max-gpus 4 \
  --families qwen3_30b_a3b_moe \
  --scales 300m \
  --gpus 4 \
  --variants 300m_ep1_mbs32_gbs2048 \
  --rerun-status no_metrics,failed,oom \
  --parallelism 1
```

Clean EP=1 600M-active run:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_h100_mfu \
  --matrix configs/scaling/h100_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/h100_moe_mfu_one_node \
  --stage h100_qwen30_ep1_replicated_mfu \
  --max-gpus 4 \
  --families qwen3_30b_a3b_moe \
  --scales 600m_active \
  --gpus 4 \
  --variants 600m_ep1_mbs16_gbs2048 \
  --rerun-status no_metrics,failed,oom \
  --parallelism 1
```

Profiler run:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_h100_mfu \
  --matrix configs/scaling/h100_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/h100_moe_mfu_one_node \
  --stage h100_qwen30_ep1_profile \
  --max-gpus 4 \
  --families qwen3_30b_a3b_moe \
  --scales 600m_active \
  --gpus 4 \
  --variants 600m_ep1_mbs8_gbs1024_torchprof \
  --rerun-status no_metrics,failed,oom \
  --parallelism 1
```

## Config Intent

- H100 node shape: 4 GPUs per node.
- MFU denominator: `756.0` H100 BF16 TFLOP/s/GPU.
- Promotion gate: `40% MFU`.
- EP=1 rows: `TP=1`, `PP=1`, `CP=1`, `EP=1`, `DP=4`.
- EP=1 rows use `model.moe_token_dispatcher_type=allgather` with expert-parallel overlap disabled; with EP group size 1, this avoids cross-rank expert-token all-to-all.
- Profiler row enables PyTorch profiler on ranks `[0,1,2,3]`, steps 12-18, with shapes enabled.
- `pipeline_tools/summarize_torch_profile.py` buckets profiler traces into communication, attention compute, MoE/expert/router compute, GEMM compute, optimizer, data input, and other.

## Follow-up Optimization Path

1. Compare EP=1 300M/600M MFU against EP=4 all-to-all overlap.
2. If EP=1 gives better MFU at small scale, keep experts replicated until model size or memory makes EP necessary.
3. Use `torch_profile_summary.csv` to decide whether the next bottleneck is attention, expert FFNs, routing/permutation, optimizer, or communication.
4. Later test decoupled attention and expert compute schedules only after the profiler shows enough attention/expert imbalance to justify that added complexity.
