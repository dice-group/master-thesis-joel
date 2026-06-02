# A40 MoE EP=1 Local Compute Results - 2026-05-23

## Reproduce

Matrix config: [`configs/scaling/a40_multinode_scaling_matrix.yaml`](../configs/scaling/a40_multinode_scaling_matrix.yaml)

Run stages:
- `moe_ep1_next_mfu_sweep`
- `moe_ep1_next_mfu_cuda_graph_retry`
- `moe_ep1_winner_exact_profile`
- `moe_ep1_final_mfu_push`
- profiler evidence from `moe_ep1_profile_selected`

Commands:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_next_mfu_20260523 \
  --stage moe_ep1_next_mfu_sweep \
  --max-gpus 3 \
  --parallelism 4 \
  --rerun-status dry_run,failed

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_next_mfu_cuda_graph_retry_20260523 \
  --stage moe_ep1_next_mfu_cuda_graph_retry \
  --max-gpus 3 \
  --parallelism 4 \
  --rerun-status dry_run,failed

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_winner_exact_profile_20260523 \
  --stage moe_ep1_winner_exact_profile \
  --max-gpus 3 \
  --parallelism 1 \
  --rerun-status dry_run,failed

PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_final_mfu_push_20260523 \
  --stage moe_ep1_final_mfu_push \
  --max-gpus 3 \
  --parallelism 4 \
  --rerun-status dry_run,failed
```

Result tables:
- `outputs/pipeline_runs/a40_moe_ep1_next_mfu_20260523/analysis/all_probe_results.csv`
- `outputs/pipeline_runs/a40_moe_ep1_next_mfu_cuda_graph_retry_20260523/analysis/all_probe_results.csv`
- `outputs/pipeline_runs/a40_moe_ep1_final_mfu_push_20260523/analysis/all_probe_results.csv`
- `outputs/pipeline_runs/a40_moe_ep1_winner_exact_profile_20260523/analysis/all_probe_results.csv`
- `outputs/pipeline_runs/a40_moe_ep1_capacity_quality_validation_20260523/analysis/all_probe_results.csv`
- `outputs/pipeline_runs/a40_moe_ep1_capacity_quality_dropmetrics_20260523/analysis/all_probe_results.csv`
- `outputs/pipeline_runs/a40_moe_ep1_winner_exact_profile_20260523/analysis/nsys_csv/`
- `outputs/pipeline_runs/a40_moe_ep1_selected_profile_20260523/analysis/nsys_csv/`

## Latest Sweep Results

Best MFU row:

- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.55, no padding: `43.93% MFU`, `63,458.55 tok/s`, `30.907GB`, `OK`.

Interpretation: this is the A40 benchmark winner, not yet a production-safe
pretraining recipe. With Megatron-Core token dropping, expert capacity is:

```text
capacity = tokens_per_rank * topk * capacity_factor / num_experts
```

Tokens or assignments above capacity are dropped. `capacity_factor=0.55` is
therefore aggressive and likely wins by reducing routed expert work. Treat it
as a performance upper bound until dropped-assignment rate and validation loss
match safer baselines.

Previous locked baseline:

- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.75, no padding: `37.39% MFU`, `54,194 tok/s`, `33.738GB`, `OK`.

## Capacity Validation Decision

Use `cf=0.65` as the current A40 production candidate, not `cf=0.55`.

- MFU benchmark only: EP=1, DP=3, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.55, no padding: `43.01% MFU`, `61.9k tok/s`, validation loss@200 `0.1789085`, late drop rate `45.1%`, zero-kept tokens observed.
- Current training candidate: EP=1, DP=3, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.65, no padding: `40.38% MFU`, `58.0k tok/s`, validation loss@200 `0.1784106`, late drop rate `35.3%`, no late zero-kept tokens.
- Conservative fallback: EP=1, DP=3, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.75, no padding: `36.27% MFU`, `52.0k tok/s`, validation loss@200 `0.1783282`, late drop rate `25.1%`, no late zero-kept tokens.
- Reference baseline: EP=1, DP=3, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=1.0, no padding: partial only, `33.17% MFU`, `47.8k tok/s`, validation loss@100 `0.1779728`, late partial drop rate `6.4%`; OOMed during validation vocab-logits allocation.

Next validation stage: `moe_ep1_capacity_long_validation` runs `cf=1.0`,
`0.75`, and `0.65` for 1000 train iterations with the same seed/data/tokens,
parseable token-drop metrics, and `validation.eval_micro_batch_size=1` to avoid
the `cf=1.0` validation OOM.

Long-validation result from
`outputs/pipeline_runs/a40_moe_ep1_capacity_long_validation_20260523`:

- High-MFU candidate: EP=1, DP=3, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.65, no padding: `40.23% MFU`, `57.84k tok/s`, `33.635GB`, final validation loss `0.1720872`, last-100 drop rate `35.60%`, last-100 zero-kept avg `465.72`, max `4766`.
- Safer capacity candidate: EP=1, DP=3, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.75, no padding: `36.07% MFU`, `51.82k tok/s`, `34.673GB`, final validation loss `0.2134420`, last-100 drop rate `25.66%`, last-100 zero-kept avg `0`, max `0`.
- Reference baseline: EP=1, DP=3, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=1.0, no padding: partial only, `33.02% MFU`, `47.31k tok/s`, `36.627GB`, last validation loss `0.1773861` at iter 600, last-100 drop rate `5.95%`, zero-kept avg/max `0/0`; OOMed again during validation.

Decision after the 1000-step run: `cf=0.65` is the best completed `>40%` A40
MFU row, but it is not production-clean under the strict zero-kept gate.
`cf=0.75` is the safer capacity row by token-drop metrics, but it misses the
`40%` MFU target and has noisy fixture validation. A complete `cf=1.0`
reference still needs a lowered train microbatch, because the eval microbatch
override did not change the OOM logits shape. The follow-up stage is
`moe_ep1_capacity_reference_mbs2_validation`.

`cf=1.0` MBS=2 reference result from
`outputs/pipeline_runs/a40_moe_ep1_capacity_reference_mbs2_validation_20260523`:

- Conservative reference: EP=1, DP=3, 12 experts, top-4, MBS=2, GBS=108, capacity_factor=1.0, no padding: completed on Slurm job `1717780` in `02:46:07`, final perf line `31.13% MFU`, `44.71k tok/s`, max allocated/reserved memory `28.820/31.222GB`, final validation loss `0.2207973`, final validation-set loss `0.1993199`, last-100 drop rate `5.74%`, last-100 zero-kept avg/max `0/0`.

Decision after the MBS=2 reference: lowering train MBS fixes the `cf=1.0`
validation OOM and gives a clean low-drop reference, but it is far below the
`40%` MFU target. Keep `cf=1.0` MBS=2 as the conservative quality anchor, keep
`cf=0.75` as the safer capacity fallback, and keep `cf=0.65` as the current
`>40%` A40 candidate only if longer validation tolerates its nonzero zero-kept
tail.

Safer baselines to keep:

- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.75, no padding: `37.39% MFU`, `54,194 tok/s`, `33.738GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=1.0, no padding: closest profiled capacity-1.0 row had `32.35%` profiled MFU and `46,868.84 tok/s` under Nsight overhead.

Other viable rows:

- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.60, no padding: `42.47% MFU`, `61,339.47 tok/s`, `31.780GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.65, no padding: `41.39% MFU`, `59,934.15 tok/s`, `32.635GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.70, no padding: `38.74% MFU`, `56,134.33 tok/s`, `33.437GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.80, no padding: `36.07% MFU`, `52,281.17 tok/s`, `34.622GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-4, MBS=3, GBS=108, capacity_factor=0.90, no padding: `34.92% MFU`, `50,510.74 tok/s`, `35.619GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 8 experts, top-2, MBS=4, GBS=144, capacity_factor=1.0, no padding: `33.08% MFU`, `72,666.61 tok/s`, `29.134GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 8 experts, top-3, MBS=4, GBS=144, capacity_factor=1.0, no padding: `34.47% MFU`, `59,846.13 tok/s`, `33.915GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 4 experts, top-1, MBS=3, GBS=108, moe_ffn_hidden_size=4096, capacity_factor=1.0, no padding: `32.60% MFU`, `71,582.18 tok/s`, `24.204GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 10 experts, top-4, MBS=3, GBS=108, capacity_factor=0.75, no padding: `38.31% MFU`, `55,472.99 tok/s`, `31.705GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 8 experts, top-4, MBS=3, GBS=108, capacity_factor=0.75, no padding: `37.94% MFU`, `54,706.37 tok/s`, `30.967GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 12 experts, top-3, MBS=3, GBS=108, capacity_factor=0.75, no padding: `36.49% MFU`, `63,749.82 tok/s`, `30.543GB`, `OK`.
- EP=1, DP=3, TP=1, PP=1, CP=1, 10 experts, top-3, MBS=3, GBS=108, capacity_factor=0.75, no padding: `36.06% MFU`, `63,008.65 tok/s`, `28.026GB`, `OK`.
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

EP=1, DP=3, 12 experts, top-4, MBS=3, capacity_factor=0.75, no padding, exact profiled baseline:
- GPU kernels: GEMM `38.57%` / `38.994s` / `151,847` launches; routing/permute/copy/sort/cat `29.52%` / `29.845s` / `151,293` launches; elementwise/vector `16.73%` / `16.917s` / `95,132` launches.
- Other GPU kernels: attention `8.86%` / `8.957s` / `6,048` launches; NCCL `5.12%` / `5.176s` / `18,744` launches.
- CUDA API: `cudaMemcpyAsync` `41.90%` / `34.021s` / `7,656` calls; `cudaLaunchKernel` `25.60%` / `20.786s` / `406,826` calls; `cudaStreamSynchronize` `18.80%` / `15.272s` / `4,488` calls.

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
- Best MFU benchmark path is currently 12 experts, top-4, MBS3, no padding, capacity_factor `0.55`: `43.93%` MFU.
- `capacity_factor=0.60` and `0.65` also exceed `40%` MFU. Higher capacity regresses: `0.70` is `38.74%`, `0.80` is `36.07%`, and `0.90` is `34.92%`.
- Treat `capacity_factor=0.55` as a benchmark winner only. The parsed drop run shows about `45.1%` late dropped assignments plus zero-kept tokens, which is too risky for production pretraining without longer quality evidence.
- Treat `capacity_factor=0.65` as the current high-MFU candidate: the 1000-step run keeps `>40%` MFU, but still has nonzero late zero-kept tokens.
- Treat `capacity_factor=0.75` as the safer token-drop candidate: the final 100 train records had zero zero-kept tokens, but MFU was only `36.07%`.
- Best tok/s path is 8 experts, top-2, MBS4, no padding: `72.7k tok/s`, but only `33.08%` MFU.
- Partial attention CUDA graphs were not useful here. The successful graph rows matched or slightly underperformed their non-graph controls, while some graph rows OOMed.
- Larger expert FFN can improve compute density, but current MBS4 attempts OOM. Retry only with MBS3 or lower capacity if this path remains interesting.
- The remaining bottleneck is local MoE fragmentation, not inter-node communication: routing/permutation/copy is about `30-33%`, elementwise is about `17-21%`, and CUDA API time is dominated by memcpy, kernel launches, and stream sync.

## Required Validation Before Production

Implementation note: the study runner now supports opt-in Bridge-side token-drop
metrics through `BRIDGE_MOE_TOKEN_DROP_METRICS=1`. The hook wraps the
Megatron-Core router token-dropping helper at runtime without editing
`external/Megatron-Bridge/3rdparty/Megatron-LM/` and emits parseable
`[moe_token_drop]` lines in Slurm logs.

Track per MoE layer:

- `routed_assignments`
- `kept_assignments`
- `dropped_assignments`
- `dropped_assignment_rate`
- `tokens_with_zero_kept_experts`
- `tokens_with_1_kept_experts`
- `tokens_with_2_kept_experts`
- `tokens_with_3_kept_experts`
- `tokens_with_4_kept_experts`

Reproducible stages:

- `moe_ep1_a40_locked_baselines`: locks `cf=0.55` as the MFU benchmark and
  `cf=0.75` as the safer A40 baseline.
- `moe_ep1_capacity_quality_validation`: runs `cf=1.0`, `0.75`, `0.65`, and
  `0.55` with the same seed/data/tokens, validation enabled, and token-drop
  counters logged.
- `moe_ep1_capacity_long_validation`: runs `cf=1.0`, `0.75`, and `0.65` for
  longer validation with `validation.eval_micro_batch_size=1` to complete the
  `cf=1.0` reference. Result: `cf=1.0` still OOMed during validation, so the
  next reference run should reduce train `micro_batch_size`, not only eval
  microbatch.
- `moe_ep1_capacity_reference_mbs2_validation`: reruns only the `cf=1.0`
  reference with MBS=2, GBS=108, and the same validation cadence to avoid the
  validation logits OOM. Result: completed; use it as the conservative
  low-drop reference, not as an MFU candidate.

Validation matrix:

| config | purpose |
| --- | --- |
| `cf=1.0` | conservative reference |
| `cf=0.75` | safer high-MFU baseline |
| `cf=0.65` | still >40% MFU, likely less risky than 0.55 |
| `cf=0.55` | benchmark winner |

Run with the same seed, same data, same token budget, and compare validation
loss plus dropped-assignment metrics. Do not promote `cf=0.55` to real
pretraining if loss or dropped-token statistics diverge from `cf=1.0` or
`cf=0.75`.
