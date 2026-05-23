# A40 MoE EP=1 Local Compute Results - 2026-05-23

## Reproduce

Matrix config: [`configs/scaling/a40_multinode_scaling_matrix.yaml`](../configs/scaling/a40_multinode_scaling_matrix.yaml)

Run stages:
- `moe_ep1_next_mfu_sweep`
- `moe_ep1_next_mfu_cuda_graph_retry`
- profiler evidence from `moe_ep1_profile_selected`

Commands:

```bash
python -m pipeline_tools.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_next_mfu_20260523 \
  --stage moe_ep1_next_mfu_sweep \
  --max-gpus 3 \
  --parallelism 4 \
  --rerun-status dry_run,failed

python -m pipeline_tools.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_next_mfu_cuda_graph_retry_20260523 \
  --stage moe_ep1_next_mfu_cuda_graph_retry \
  --max-gpus 3 \
  --parallelism 4 \
  --rerun-status dry_run,failed
```

Result tables:
- `outputs/pipeline_runs/a40_moe_ep1_next_mfu_20260523/analysis/all_probe_results.csv`
- `outputs/pipeline_runs/a40_moe_ep1_next_mfu_cuda_graph_retry_20260523/analysis/all_probe_results.csv`
- `outputs/pipeline_runs/a40_moe_ep1_selected_profile_20260523/analysis/nsys_csv/`

## Local Baseline Reproduction

Baseline output roots:
- metrics: `outputs/pipeline_runs/a40_moe_ep1_best_repro_20260523`
- profiling: `outputs/pipeline_runs/a40_moe_ep1_best_profile_repro_20260523`

Exact reproduced baseline:
- family: `qwen3_235b_a22b_moe`
- scale: `600m_active`
- GPUs: 3 A40 GPUs on 1 node
- parallelism: TP=1, PP=1, CP=1, EP=1, DP=3, ETP=1
- MoE shape: 12 experts, top-4, capacity_factor `0.75`, no expert padding
- batch: MBS=3, GBS=108, sequence length 4096

Reproduction jobs:
- metrics job `1717426`: `36.86% MFU`, `52,863.93 tok/s` median, `55.19` model TFLOP/s/GPU mean, `33.737GB` max allocated, `37.143GB` max reserved.
- profiling job `1717431`: `36.58% MFU`, `52,373.87 tok/s` median, `54.76` model TFLOP/s/GPU mean, `33.743GB` max allocated, `37.143GB` max reserved.

Profiling artifacts:
- raw Nsight report: `outputs/pipeline_runs/a40_moe_ep1_best_profile_repro_20260523/moe_ep1_profile_selected/qwen3_235b_a22b_moe/600m_active/g3/ep1_profile_winner_cf075_no_pad_e12_top4_mbs3_gbs108/runs/nsys/profile_0.nsys-rep`
- SQLite export: `outputs/pipeline_runs/a40_moe_ep1_best_profile_repro_20260523/moe_ep1_profile_selected/qwen3_235b_a22b_moe/600m_active/g3/ep1_profile_winner_cf075_no_pad_e12_top4_mbs3_gbs108/runs/nsys/profile_0.sqlite`
- extracted stats: `outputs/pipeline_runs/a40_moe_ep1_best_profile_repro_20260523/analysis/profile_0_stats_*.csv`

Observed profile shape from the exact reproduced winner:
- GPU kernels: leading GEMM kernels account for the largest useful compute share; top entries are BF16 Ampere GEMMs at `14.7%`, `8.3%`, `6.5%`, and `4.1%` of GPU kernel time.
- Attention: flash attention backward is `6.6%`, flash attention forward is `2.1%`.
- Communication: NCCL reduce-scatter is visible at `2.7%` of GPU kernel time for this EP=1/DP=3 run, but is not the dominant bottleneck.
- Routing and dispatch overhead: Triton routing/softmax/copy kernels and elementwise copies remain material; examples include `triton_red_fused_copy__exp_sub_sum_unsqueeze_2` at `3.2%` and BF16 copy kernels at `3.1%`.
- CUDA API: `cudaMemcpyAsync` `40.8%`, `cudaLaunchKernel` `25.1%`, and `cudaStreamSynchronize` `17.7%`.
- NVTX ranges: `:nvte_multi_tensor_gemm` `31.6%`, `:nvte_cublas_gemm_v2` `29.4%`, `:nvte_flash_attn_bwd` `6.0%`, `:nvte_rmsnorm_bwd` `4.4%`, CCCL radix sort `0.5%`, and CCCL exclusive scan `0.4%`.

Use this reproduced EP=1 winner as the A40 baseline before transferring the efficiency recipe to Kimi, GLM, and DeepSeek-style MoE variants.

## Latest Sweep Results

Best MFU row:

- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.75, no padding: `37.39% MFU`, `54,194 tok/s`, `33.738GB`, `OK`.

Other viable rows:

- EP=1, DP=3, TP=1, PP=1, CP=1, 8 experts, top-2, MBS=4, GBS=144, capacity_factor=1.0, no padding: `33.08% MFU`, `72,666.61 tok/s`, `29.134GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 8 experts, top-3, MBS=4, GBS=144, capacity_factor=1.0, no padding: `34.47% MFU`, `59,846.13 tok/s`, `33.915GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 4 experts, top-1, MBS=3, GBS=108, moe_ffn_hidden_size=4096, capacity_factor=1.0, no padding: `32.60% MFU`, `71,582.18 tok/s`, `24.204GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 8 experts, top-2, MBS=4, GBS=144, capacity_factor=1.0, no padding, CUDA graph attention: `33.05% MFU`, `72,510.50 tok/s`, `29.134GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 6 experts, top-2, MBS=4, GBS=144, capacity_factor=1.0, no padding, CUDA graph attention: `32.97% MFU`, `72,367.27 tok/s`, `28.490GB`, `OK`.

Failed or non-promotable rows:

- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=1.25, no padding: `OOM`, partial `33.67% MFU`, `48,478.15 tok/s`, `38.623GB`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 6 experts, top-2, MBS=4, GBS=144, moe_ffn_hidden_size=3072, capacity_factor=1.0, no padding: `OOM`, partial `35.24% MFU`, `61,503.30 tok/s`, `37.196GB`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 4 experts, top-2, MBS=4, GBS=144, moe_ffn_hidden_size=4096, capacity_factor=1.0, no padding: `OOM`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=1.0, no padding, CUDA graph attention: `OOM`, partial `35.00% MFU`, `51,002.54 tok/s`, `35.664GB`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 8 experts, top-3, MBS=4, GBS=144, capacity_factor=1.0, no padding, CUDA graph attention: `OOM`, partial `34.50% MFU`, `60,169.34 tok/s`, `33.391GB`.

## Profiler Evidence

The latest sweep rows were clean MFU runs, not all Nsight-profiled. Exact kernel CSVs exist for selected analogues in `outputs/pipeline_runs/a40_moe_ep1_selected_profile_20260523/analysis/nsys_csv/`.

EP=1, DP=3, 12 experts, top-4, MBS=3, capacity_factor=1.0, no padding, profiled analogue for the `capacity_factor=0.75` winner:
- GPU kernels: GEMM `39.49%` / `44.166s` / `152,836` launches; routing/permute/copy/sort/cat `29.98%` / `33.533s` / `151,409` launches; elementwise/vector `16.70%` / `18.682s` / `95,824` launches.
- Other GPU kernels: attention `8.10%` / `9.054s` / `6,048` launches; NCCL `4.65%` / `5.202s` / `18,886` launches.
- CUDA API: `cudaMemcpyAsync` `43.10%` / `38.974s` / `7,661` calls; `cudaLaunchKernel` `25.40%` / `22.980s` / `408,114` calls; `cudaStreamSynchronize` `17.20%` / `15.575s` / `4,488` calls.

EP=1, DP=3, 6 experts, top-2, MBS=4, capacity_factor default, no padding, profiled analogue for top-2 MBS4 rows:
- GPU kernels: routing/permute/copy/sort/cat `32.60%` / `34.407s` / `140,558` launches; GEMM `30.86%` / `32.570s` / `79,411` launches; elementwise/vector `20.58%` / `21.713s` / `92,634` launches.
- Other GPU kernels: attention `11.20%` / `11.820s` / `6,056` launches; NCCL `3.33%` / `3.514s` / `18,712` launches.
- CUDA API: `cudaMemcpyAsync` `47.70%` / `43.065s` / `5,652` calls; `cudaLaunchKernel` `23.50%` / `21.225s` / `316,248` calls; `cudaStreamSynchronize` `18.30%` / `16.565s` / `4,496` calls.

EP=1, DP=3, 4 experts, top-1, MBS=3, capacity_factor default, no padding, profiled analogue for top-1 rows:
- GPU kernels: routing/permute/copy/sort/cat `32.99%` / `20.337s` / `140,258` launches; GEMM `26.34%` / `16.238s` / `57,417` launches; elementwise/vector `20.81%` / `12.831s` / `88,504` launches.
- Other GPU kernels: attention `14.48%` / `8.927s` / `6,048` launches; NCCL `3.58%` / `2.206s` / `18,727` launches.
- CUDA API: `cudaMemcpyAsync` `46.90%` / `23.250s` / `5,644` calls; `cudaStreamSynchronize` `23.10%` / `11.463s` / `4,488` calls; `cudaLaunchKernel` `16.50%` / `8.178s` / `296,745` calls.

EP=1, DP=3, 12 experts, top-4, MBS=3, dropless, profiled control:
- GPU kernels: GEMM `38.40%` / `46.856s` / `147,591` launches; routing/permute/copy/sort/cat `30.55%` / `37.274s` / `141,253` launches; elementwise/vector `18.16%` / `22.156s` / `96,517` launches.
- Other GPU kernels: attention `7.45%` / `9.093s` / `6,054` launches; NCCL `4.46%` / `5.443s` / `18,767` launches.
- CUDA API: `cudaMemcpyAsync` `44.50%` / `45.143s` / `5,650` calls; `cudaLaunchKernel` `25.00%` / `25.332s` / `388,264` calls; `cudaStreamSynchronize` `15.90%` / `16.108s` / `4,494` calls.

## Conclusions

- Keep `EP=1` for this 600M-active Qwen3 MoE shape. Earlier EP=3 was communication-bound; EP=1 reduced NCCL to about `3-5%` in these local-compute profiles.
- Best MFU path is currently 12 experts, top-4, MBS3, no padding, capacity_factor `0.75`: `37.39%` MFU.
- Best tok/s path is 8 experts, top-2, MBS4, no padding: `72.7k tok/s`, but only `33.08%` MFU.
- Partial attention CUDA graphs were not useful here. The successful graph rows matched or slightly underperformed their non-graph controls, while some graph rows OOMed.
- Larger expert FFN can improve compute density, but current MBS4 attempts OOM. Retry only with MBS3 or lower capacity if this path remains interesting.
- The remaining bottleneck is local MoE fragmentation, not inter-node communication: routing/permutation/copy is about `30-33%`, elementwise is about `17-21%`, and CUDA API time is dominated by memcpy, kernel launches, and stream sync.
