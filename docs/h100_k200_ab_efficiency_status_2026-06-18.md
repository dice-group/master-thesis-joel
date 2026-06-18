# H100 K200 A/B Efficiency Status

Short status after the H100 single-GPU A/B MoE calibration pass.

## What Was Done

- Ran clean non-profiled A/B confirmations with the H100 SXM BF16 denominator: 989.5 TFLOP/s/GPU.
- Ran a focused B/E32 optimization sweep with single-GPU EP1/allgather rows.
- Recomputed the scaling-law GPU-hour budget using measured A/B winners where available.

## Current Winners

| row | config | tok/s/GPU | active MFU | reserved memory |
| --- | --- | ---: | ---: | ---: |
| A/E4 | MBS64 | 502,095 | 28.25% | 65.4 GB |
| A/E16 | MBS64 | 460,306 | 25.90% | 68.0 GB |
| A/E32 | MBS64 | 416,465 | 23.43% | 71.8 GB |
| B/E4 | MBS32 | 248,148 | 28.64% | 54.5 GB |
| B/E16 | MBS32 | 230,365 | 26.58% | 71.5 GB |
| B/E32 | MBS32 + precision-aware optimizer | 214,740 | 24.78% | 75.1 GB |

## B/E32 Conclusion

Plain B/E32 MBS32 was slightly faster at 216,675 tok/s/GPU, but reserved 92.6 GB and fails the 84 GB memory gate. The selected production-viable row is therefore MBS32 with precision-aware optimizer.

Compared with the clean B/E32 MBS16 row, this improves throughput by about 16.3% and adds 3.48 active-MFU points while staying memory-safe.

## Budget

- Total logical single-GPU estimate: 3,081.428 GPU-hours for 64 trajectories.
- A/B MoE rows use measured throughput.
- C/D and dense E1 rows remain fallback estimates at 35% MFU.
- Exclusive-node Slurm accounting from measurement jobs should not be used as the logical training budget.

## Decision

A/B MoE rows are now measured well enough for planning. B/E32 is improved but still below the 35% ideal target, so launch it only with the recomputed GPU-hour budget unless further optimization is done.

Primary artifacts:

- `outputs/pipeline_runs/h100_k200_ab_single_gpu_moe_efficiency/analysis/h100_k200_ab_efficiency_report.md`
- `outputs/pipeline_runs/h100_k200_b_e32_single_gpu_opt/analysis/mfu_ranked_results.csv`
- `outputs/pipeline_runs/h100_k200_b_e32_single_gpu_opt/analysis/budget/h100_scaling_law_gpu_hour_budget.md`
