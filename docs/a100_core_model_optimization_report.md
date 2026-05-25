# A100 Core Model MFU Optimization Report

This report is dataset-independent. It promotes one A100 training layout per
`(ladder, E)` for the 4 x 4 thesis Switch/SwiGLU core-model grid.

Promotion policy: prefer dropless MoE routing; use `capacity_factor=1.0`
without expert-input padding only as the first fallback and report drop
metrics. Lower capacity factors are diagnostics only.

Frozen A100 policy: use `EP=1` whenever it fits. Use distributed optimizer plus
DP communication overlap to recover memory and increase microbatch size. Do not
enable selective recompute by default for these A100 rows; it reduced MFU in the
focused pass. Treat `EP>1` as a memory fallback, not a throughput optimization,
unless a dispatcher/topology pass reduces exposed NCCL below the stop threshold.

Systems-validity note: dense rows and EP1 MoE rows are compute-clean after this
policy. Rows that require EP2+ are feasible but hardware/topology constrained
on this A100 setup because local expert batches are small and all-to-all is
exposed.

Final validation pass: the narrow EP2 dispatcher retry did not fully rescue the
communication-bound rows, but a focused MBS and
`CUDA_DEVICE_MAX_CONNECTIONS` pass recovered better clean EP2 operating points:
B/E32 now uses MBS10/CM8 at 25.29% MFU and C/E16 uses MBS4/CM2 at 26.05% MFU.
Flex/DeepEP remains blocked on this Noctua2 build because DeepEP was compiled
without NVSHMEM support. PyTorch profiler rows for these recovered EP2 configs
stalled before training; use Nsight Systems or a simpler non-distopt profiler
variant for any further kernel attribution. The previously frozen EP1 winners
have Nsight Systems traces under
`focused_winner_nsys_profiles/*/nsys/profile.nsys-rep`; exported CUDA summaries
are in `analysis/nsys_winner_stats/`. A follow-up clean microbatch expansion
pass improved D/E4 and B/E16 further; those clean rows are now the source of
truth for promotion.

## Promoted Layouts

| ladder | E | scale | status | TP/PP/CP/EP/ETP | DP/EDP | MBS | GBS | seq | capacity | MFU % | TFLOP/s/GPU | tok/s/GPU | step ms | memory alloc/reserved | drop metrics |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| A | 1 | `thesis_a_e1` | ok | 1/1/1/1/1 | 4/4 | 16 | 128 | 2048 | dense | 37.64 | 117.43 | 286183.41 | 229.0 | 12.25/15.739 GB | n/a |
| A | 4 | `thesis_a_e4` | ok | 1/1/1/1/1 | 4/4 | 16 | 256 | 2048 | dropless | 30.71 | 95.83 | 233473.46 | 561.4 | 14.396/17.494 GB | not logged |
| A | 16 | `thesis_a_e16` | ok | 1/1/1/1/1 | 4/4 | 32 | 512 | 2048 | dropless | 31.42 | 98.04 | 239008.02 | 1096.8 | 30.229/35.966 GB | not logged |
| A | 32 | `thesis_a_e32` | ok | 1/1/1/1/1 | 4/4 | 30 | 480 | 2048 | dropless | 30.66 | 95.66 | 232661.17 | 1056.3 | 28.236/35.205 GB | not logged |
| B | 1 | `thesis_b_e1` | ok | 1/1/1/1/1 | 4/4 | 16 | 256 | 2048 | dense | 45.19 | 140.99 | 146867.61 | 892.45 | 21.853/24.568 GB | n/a |
| B | 4 | `thesis_b_e4` | ok | 1/1/1/1/1 | 4/4 | 16 | 256 | 2048 | dropless | 35.49 | 110.73 | 115258.53 | 1137.2 | 27.822/29.247 GB | not logged |
| B | 16 | `thesis_b_e16` | ok | 1/1/1/1/1 | 4/4 | 18 | 576 | 2048 | dropless | 35.18 | 109.77 | 114944.07 | 2565.7 | 33.906/37.793 GB | not logged |
| B | 32 | `thesis_b_e32` | ok | 1/1/1/2/1 | 4/2 | 10 | 640 | 2048 | dropless | 25.29 | 78.91 | 91136.14 | 3595.5 | 28.262/35.257 GB | not logged |
| C | 1 | `thesis_c_e1` | ok | 1/1/1/1/1 | 4/4 | 8 | 128 | 2048 | dense | 47.51 | 148.22 | 77824.49 | 842.1 | 21.034/22.511 GB | n/a |
| C | 4 | `thesis_c_e4` | ok | 1/1/1/1/1 | 4/4 | 8 | 128 | 2048 | dropless | 36.69 | 114.47 | 60044.89 | 1091.45 | 31.379/31.923 GB | not logged |
| C | 16 | `thesis_c_e16` | ok | 1/1/1/2/1 | 4/2 | 4 | 256 | 2048 | dropless | 26.05 | 81.26 | 44192.99 | 2965.9 | 26.836/30.621 GB | not logged |
| C | 32 | `thesis_c_e32` | ok | 1/1/1/4/1 | 4/1 | 2 | 128 | 2048 | dropless | 14.35 | 44.78 | 23508.56 | 2787.75 | 31.707/34.219 GB | not logged |
| D | 1 | `thesis_d_e1` | ok | 1/1/1/1/1 | 4/4 | 4 | 64 | 2048 | dense | 48.08 | 150.02 | 44564.12 | 735.3 | 21.63/23.056 GB | n/a |
| D | 4 | `thesis_d_e4` | ok | 1/1/1/1/1 | 4/4 | 7 | 112 | 2048 | dropless | 39.33 | 122.71 | 37201.34 | 1541.45 | 35.469/37.533 GB | not logged |
| D | 16 | `thesis_d_e16` | ok | 1/1/1/4/1 | 4/1 | 1 | 64 | 2048 | dropless | 11.05 | 34.46 | 10170.24 | 3221.95 | 31.251/33.97 GB | not logged |
| D | 32 | `thesis_d_e32` | ok | 1/1/1/8/1 | 8/1 | 1 | 64 | 2048 | dropless | 8.86 | 27.66 | 8571.73 | 1911.4 | 31.812/34.819 GB | not logged |

## Recommended Commands

Use the matrix driver and the generated per-row profile for exact reruns.

| scale | stage | variant | generated config | profile | row root |
| --- | --- | --- | --- | --- | --- |
| `thesis_a_e1` | `first_wave_a_e1_e4_clean_profile` | `dense_clean_mbs16` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_a_e1_e4_clean_profile/thesis_switch_swiglu/thesis_a_e1/g4/dense_clean_mbs16/scaling_config.json` | `scaling_first_wave_a_e1_e4_clean_profile_thesis_switch_swiglu_thesis_a_e1_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_a_e1_e4_clean_profile/thesis_switch_swiglu/thesis_a_e1/g4/dense_clean_mbs16` |
| `thesis_a_e4` | `a_e4_ep1_batch_nextpass` | `ep1_clean_mbs16_gbs256` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/a_e4_ep1_batch_nextpass/thesis_switch_swiglu/thesis_a_e4/g4/ep1_clean_mbs16_gbs256/scaling_config.json` | `scaling_a_e4_ep1_batch_nextpass_thesis_switch_swiglu_thesis_a_e4_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/a_e4_ep1_batch_nextpass/thesis_switch_swiglu/thesis_a_e4/g4/ep1_clean_mbs16_gbs256` |
| `thesis_a_e16` | `e16_e32_batch_scale` | `a_e16_ep1_mbs32_gbs512` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_a_e16/g4/a_e16_ep1_mbs32_gbs512/scaling_config.json` | `scaling_e16_e32_batch_scale_thesis_switch_swiglu_thesis_a_e16_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_a_e16/g4/a_e16_ep1_mbs32_gbs512` |
| `thesis_a_e32` | `focused_a_e32_batch_recovery` | `a_e32_ep1_mbs30_distopt_gbs480` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_a_e32_batch_recovery/thesis_switch_swiglu/thesis_a_e32/g4/a_e32_ep1_mbs30_distopt_gbs480/scaling_config.json` | `scaling_focused_a_e32_batch_recovery_thesis_switch_swiglu_thesis_a_e32_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_a_e32_batch_recovery/thesis_switch_swiglu/thesis_a_e32/g4/a_e32_ep1_mbs30_distopt_gbs480` |
| `thesis_b_e1` | `first_wave_b_e1_e4_clean_profile` | `dense_clean_mbs16` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e1/g4/dense_clean_mbs16/scaling_config.json` | `scaling_first_wave_b_e1_e4_clean_profile_thesis_switch_swiglu_thesis_b_e1_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e1/g4/dense_clean_mbs16` |
| `thesis_b_e4` | `first_wave_b_e1_e4_clean_profile` | `moe_ep1_clean_mbs16` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e4/g4/moe_ep1_clean_mbs16/scaling_config.json` | `scaling_first_wave_b_e1_e4_clean_profile_thesis_switch_swiglu_thesis_b_e4_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e4/g4/moe_ep1_clean_mbs16` |
| `thesis_b_e16` | `focused_ep1_mbs_expansion_nextpass` | `b_e16_ep1_mbs18_distopt_gbs576` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_ep1_mbs_expansion_nextpass/thesis_switch_swiglu/thesis_b_e16/g4/b_e16_ep1_mbs18_distopt_gbs576/scaling_config.json` | `scaling_focused_ep1_mbs_expansion_nextpass_thesis_switch_swiglu_thesis_b_e16_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_ep1_mbs_expansion_nextpass/thesis_switch_swiglu/thesis_b_e16/g4/b_e16_ep1_mbs18_distopt_gbs576` |
| `thesis_b_e32` | `focused_b_e32_mbs_edge_next` | `b_e32_ep2_mbs10_cm8_distopt_gbs640` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_b_e32_mbs_edge_next/thesis_switch_swiglu/thesis_b_e32/g4/b_e32_ep2_mbs10_cm8_distopt_gbs640/scaling_config.json` | `scaling_focused_b_e32_mbs_edge_next_thesis_switch_swiglu_thesis_b_e32_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_b_e32_mbs_edge_next/thesis_switch_swiglu/thesis_b_e32/g4/b_e32_ep2_mbs10_cm8_distopt_gbs640` |
| `thesis_c_e1` | `c_d_e1_e4_safe_profile` | `c_dense_clean_mbs8_gbs128` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_c_e1/g4/c_dense_clean_mbs8_gbs128/scaling_config.json` | `scaling_c_d_e1_e4_safe_profile_thesis_switch_swiglu_thesis_c_e1_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_c_e1/g4/c_dense_clean_mbs8_gbs128` |
| `thesis_c_e4` | `c_d_e1_e4_safe_profile` | `c_moe_ep1_clean_mbs8_gbs128` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_c_e4/g4/c_moe_ep1_clean_mbs8_gbs128/scaling_config.json` | `scaling_c_d_e1_e4_safe_profile_thesis_switch_swiglu_thesis_c_e4_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_c_e4/g4/c_moe_ep1_clean_mbs8_gbs128` |
| `thesis_c_e16` | `focused_inefficient_ep2_mbs_cm_sweep` | `c_e16_ep2_mbs4_cm2_distopt_gbs256` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_inefficient_ep2_mbs_cm_sweep/thesis_switch_swiglu/thesis_c_e16/g4/c_e16_ep2_mbs4_cm2_distopt_gbs256/scaling_config.json` | `scaling_focused_inefficient_ep2_mbs_cm_sweep_thesis_switch_swiglu_thesis_c_e16_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_inefficient_ep2_mbs_cm_sweep/thesis_switch_swiglu/thesis_c_e16/g4/c_e16_ep2_mbs4_cm2_distopt_gbs256` |
| `thesis_c_e32` | `e16_e32_batch_scale` | `c_e32_ep4_mbs2_gbs128` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_c_e32/g4/c_e32_ep4_mbs2_gbs128/scaling_config.json` | `scaling_e16_e32_batch_scale_thesis_switch_swiglu_thesis_c_e32_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_c_e32/g4/c_e32_ep4_mbs2_gbs128` |
| `thesis_d_e1` | `c_d_e1_e4_safe_profile` | `d_dense_clean_mbs4_gbs64` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_d_e1/g4/d_dense_clean_mbs4_gbs64/scaling_config.json` | `scaling_c_d_e1_e4_safe_profile_thesis_switch_swiglu_thesis_d_e1_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_d_e1/g4/d_dense_clean_mbs4_gbs64` |
| `thesis_d_e4` | `focused_ep1_edge_mbs_nextpass` | `d_e4_ep1_mbs7_distopt_gbs112` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_ep1_edge_mbs_nextpass/thesis_switch_swiglu/thesis_d_e4/g4/d_e4_ep1_mbs7_distopt_gbs112/scaling_config.json` | `scaling_focused_ep1_edge_mbs_nextpass_thesis_switch_swiglu_thesis_d_e4_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/focused_ep1_edge_mbs_nextpass/thesis_switch_swiglu/thesis_d_e4/g4/d_e4_ep1_mbs7_distopt_gbs112` |
| `thesis_d_e16` | `e16_e32_initial_fit` | `d_e16_ep4_mbs1_gbs64` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_initial_fit/thesis_switch_swiglu/thesis_d_e16/g4/d_e16_ep4_mbs1_gbs64/scaling_config.json` | `scaling_e16_e32_initial_fit_thesis_switch_swiglu_thesis_d_e16_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_initial_fit/thesis_switch_swiglu/thesis_d_e16/g4/d_e16_ep4_mbs1_gbs64` |
| `thesis_d_e32` | `d_e32_multinode_fit` | `ep8_mbs1_gbs64` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/d_e32_multinode_fit/thesis_switch_swiglu/thesis_d_e32/g8/ep8_mbs1_gbs64/scaling_config.json` | `scaling_d_e32_multinode_fit_thesis_switch_swiglu_thesis_d_e32_g8` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/d_e32_multinode_fit/thesis_switch_swiglu/thesis_d_e32/g8/ep8_mbs1_gbs64` |

## Rejected Alternatives

### `thesis_a_e1`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `dense_profile_mbs16` | 1/1/1/1/1 | 16 | 34.38 | 1132860.85 | lower MFU |

### `thesis_a_e16`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `a_e16_ep1_mbs16_gbs256` | 1/1/1/1/1 | 16 | 29.06 | 884575.67 | lower MFU |
| `a_e16_ep1_mbs4_gbs64` | 1/1/1/1/1 | 4 | 13.54 | 409600.0 | lower MFU |

### `thesis_a_e32`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `a_e32_ep1_mbs32_distopt_gbs512` | 1/1/1/1/1 | 32 | 30.59 | 930909.09 | near tie; simpler promoted layout preferred |
| `a_e32_ep1_mbs33_distopt_gbs528` | 1/1/1/1/1 | 33 | 30.61 | 929868.43 | near tie; lower MFU and higher memory than promoted MBS30 |
| `a_e32_ep1_mbs30_distopt_attn_cuda_graph_gbs480` | 1/1/1/1/1 | 30 | 30.26 | 919244.44 | attention CUDA graph was slower |
| `a_e32_ep1_mbs34_distopt_gbs544` | 1/1/1/1/1 | 34 | n/a | n/a | OOM in logits/output path |
| `a_e32_ep1_mbs28_distopt_gbs448` | 1/1/1/1/1 | 28 | 30.36 | 922624.57 | near tie; simpler promoted layout preferred |
| `a_e32_ep1_mbs32_selective_distopt_gbs512` | 1/1/1/1/1 | 32 | 29.73 | 903399.67 | lower MFU |
| `a_e32_ep1_mbs24_gbs384` | 1/1/1/1/1 | 24 | 29.2 | 887821.18 | lower MFU |
| `a_e32_ep1_mbs16_gbs256` | 1/1/1/1/1 | 16 | 26.96 | 817922.0 | lower MFU |
| `a_e32_ep1_mbs8_gbs128` | 1/1/1/1/1 | 8 | 19.79 | 596323.93 | lower MFU |
| `a_e32_ep1_mbs2_gbs64` | 1/1/1/1/1 | 2 | 6.5 | 202803.65 | lower MFU |

### `thesis_a_e4`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `ep1_clean_mbs12_gbs192` | 1/1/1/1/1 | 12 | 28.25 | 858643.96 | lower MFU |
| `ep1_profile_mbs16_gbs256` | 1/1/1/1/1 | 16 | 28.05 | 921582.0 | lower MFU |
| `moe_ep1_clean_mbs8` | 1/1/1/1/1 | 8 | 23.5 | 710706.25 | lower MFU |
| `moe_ep2_clean_mbs8` | 1/1/1/2/1 | 8 | 19.47 | 590414.41 | lower MFU |
| `moe_ep4_clean_mbs8` | 1/1/1/4/1 | 8 | 18.05 | 549280.25 | more EP/NCCL exposure unless clearly faster |
| `moe_ep2_profile_mbs8` | 1/1/1/2/1 | 8 | 16.5 | 558228.28 | lower MFU |
| `moe_ep4_profile_mbs8` | 1/1/1/4/1 | 8 | 16.07 | 535972.19 | more EP/NCCL exposure unless clearly faster |

### `thesis_b_e1`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `dense_profile_mbs16` | 1/1/1/1/1 | 16 | 42.57 | 584099.82 | lower MFU |

### `thesis_b_e16`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `b_e16_ep1_mbs20_distopt_gbs640` | 1/1/1/1/1 | 20 | n/a | n/a | memory-ceiling failure surfaced as NCCL unhandled CUDA error |
| `b_e16_ep1_mbs19_distopt_gbs608` | 1/1/1/1/1 | 19 | n/a | n/a | memory-ceiling failure surfaced as NCCL CUDA calloc async failure |
| `b_e16_ep1_mbs16_distopt_attn_cuda_graph_gbs512` | 1/1/1/1/1 | 16 | 34.55 | 448214.75 | attention CUDA graph did not beat MBS18 |
| `b_e16_ep1_mbs16_distopt_gbs512` | 1/1/1/1/1 | 16 | 34.51 | 453036.64 | lower MFU than promoted MBS18 |
| `b_e16_ep1_mbs16_selective_distopt_gbs512` | 1/1/1/1/1 | 16 | 33.64 | 438762.27 | lower MFU |
| `b_e16_ep1_mbs12_distopt_gbs384` | 1/1/1/1/1 | 12 | 33.5 | 440874.54 | lower MFU |
| `b_e16_ep1_mbs8_gbs256` | 1/1/1/1/1 | 8 | 29.68 | 391756.71 | lower MFU |
| `b_e16_ep1_mbs4_gbs128` | 1/1/1/1/1 | 4 | 20.66 | 270726.01 | lower MFU |
| `b_e16_ep1_mbs2_gbs64` | 1/1/1/1/1 | 2 | 11.55 | 151809.13 | lower MFU |

### `thesis_b_e32`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `b_e32_ep2_mbs12_cm8_distopt_gbs768` | 1/1/1/2/1 | 12 | n/a | n/a | stalled before training at 0% GPU utilization |
| `b_e32_ep2_mbs10_cm2_distopt_gbs640` | 1/1/1/2/1 | 10 | n/a | n/a | stalled before training at 0% GPU utilization |
| `b_e32_ep2_mbs8_cm2_distopt_gbs512` | 1/1/1/2/1 | 8 | 24.01 | 348265.77 | lower MFU than promoted MBS10/CM8 |
| `b_e32_ep2_mbs6_cm8_distopt_gbs384` | 1/1/1/2/1 | 6 | 22.73 | 294709.39 | lower MFU |
| `b_e32_ep2_mbs6_cm1_distopt_gbs384` | 1/1/1/2/1 | 6 | 20.27 | 293247.82 | lower MFU |
| `b_e32_ep2_mbs6_cm2_distopt_gbs384` | 1/1/1/2/1 | 6 | n/a | n/a | stalled before training |
| `b_e32_ep2_mbs4_gbs256` | 1/1/1/2/1 | 4 | 16.03 | 209380.20 | lower MFU |
| `b_e32_ep2_mbs4_overlap_profile` | 1/1/1/2/1 | 4 | 13.35 | 188082.01 | lower MFU |
| `b_e32_ep2_mbs2_gbs128` | 1/1/1/2/1 | 2 | 8.5 | 110646.63 | lower MFU |
| `b_e32_ep2_mbs1_gbs64` | 1/1/1/2/1 | 1 | 4.33 | 56633.25 | lower MFU |

### `thesis_b_e4`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `moe_ep1_profile_mbs16` | 1/1/1/1/1 | 16 | 33.32 | 460143.94 | lower MFU |

### `thesis_c_e1`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `c_dense_profile_mbs8_gbs128` | 1/1/1/1/1 | 8 | 44.96 | 312373.69 | lower MFU |

### `thesis_c_e16`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `c_e16_ep2_mbs8_cm2_distopt_gbs512` | 1/1/1/2/1 | 8 | n/a | n/a | NCCL failure |
| `c_e16_ep2_mbs6_cm2_distopt_gbs384` | 1/1/1/2/1 | 6 | n/a | n/a | stalled before training |
| `c_e16_ep2_mbs4_cm8_distopt_gbs256` | 1/1/1/2/1 | 4 | 24.42 | 164896.37 | lower MFU than promoted CM2 |
| `c_e16_ep2_mbs4_cm1_distopt_gbs256` | 1/1/1/2/1 | 4 | n/a | n/a | stalled before training |
| `c_e16_ep2_mbs2_gbs128` | 1/1/1/2/1 | 2 | 15.72 | 106150.52 | lower MFU |
| `c_e16_ep2_mbs2_overlap_profile` | 1/1/1/2/1 | 2 | 12.74 | 91256.7 | lower MFU |
| `c_e16_ep2_mbs1_gbs64` | 1/1/1/2/1 | 1 | 7.17 | 48045.16 | lower MFU |

### `thesis_c_e32`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `c_e32_ep4_mbs1_gbs64` | 1/1/1/4/1 | 1 | 7.1 | 47851.34 | more EP/NCCL exposure unless clearly faster |

### `thesis_c_e4`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `c_moe_ep1_profile_mbs8_gbs128` | 1/1/1/1/1 | 8 | 34.27 | 239838.98 | lower MFU |

### `thesis_d_e1`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `d_dense_profile_mbs4_gbs64` | 1/1/1/1/1 | 4 | 44.83 | 177364.01 | lower MFU |

### `thesis_d_e32`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `tp2_sp_ep8_mbs1_gbs64` | 2/1/1/8/1 | 1 | 4.92 | 37083.08 | lower MFU |

### `thesis_d_e4`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
| `ep1_cf100_clean_mbs4_gbs64` | 1/1/1/1/1 | 4 | 40.11 | 154666.35 | throughput-only capacity fallback; not promoted for study-clean dropless policy |
| `d_e4_ep1_mbs8_distopt_gbs128` | 1/1/1/1/1 | 8 | n/a | n/a | OOM in logits/output path |
| `d_e4_ep1_mbs6_distopt_gbs96` | 1/1/1/1/1 | 6 | 38.84 | 146487.35 | lower MFU than promoted MBS7 |
| `d_e4_ep1_mbs5_distopt_gbs80` | 1/1/1/1/1 | 5 | 37.63 | 142543.94 | lower MFU than promoted MBS7 |
| `d_e4_ep1_mbs4_distopt_attn_cuda_graph_gbs64` | 1/1/1/1/1 | 4 | 37.12 | 137312.87 | attention CUDA graph did not beat MBS7 |
| `d_e4_ep1_mbs4_distopt_gbs64` | 1/1/1/1/1 | 4 | 35.43 | 135945.64 | lower MFU than promoted MBS7 |
| `d_e4_ep1_mbs4_selective_distopt_gbs64` | 1/1/1/1/1 | 4 | 34.78 | 130582.32 | near tie; simpler promoted layout preferred |
| `d_e4_ep1_mbs3_distopt_gbs72` | 1/1/1/1/1 | 3 | 32.04 | 121482.95 | lower MFU |
| `ep1_cf100_clean_mbs2_gbs64` | 1/1/1/1/1 | 2 | 27.19 | 104017.14 | lower MFU |
| `ep1_clean_mbs2_gbs64` | 1/1/1/1/1 | 2 | 26.12 | 97749.27 | lower MFU |
| `ep1_profile_mbs2_gbs64` | 1/1/1/1/1 | 2 | 22.93 | 93130.6 | lower MFU |
| `ep4_clean_mbs2_gbs64` | 1/1/1/4/1 | 2 | 21.84 | 83014.76 | more EP/NCCL exposure unless clearly faster |
| `ep2_clean_mbs2_gbs64` | 1/1/1/2/1 | 2 | 20.45 | 77699.92 | lower MFU |


## Profiling Gate

Profile only promoted or near-promoted rows: one dense winner, best E4,
best E16, best E32, and every promoted row below 30% MFU. Profiler rows
are attribution evidence only; clean non-profiler rows remain the MFU
source of truth.

## Final A100 Policy

For Noctua2 A100 scaling-law runs, `EP=1` is the default and preferred layout
whenever it fits. Memory recovery should use distributed optimizer plus DP
communication overlap:

```text
ddp.use_distributed_optimizer=true
optimizer.use_distributed_optimizer=true
ddp.overlap_grad_reduce=true
ddp.overlap_param_gather=true
```

Selective recomputation is disabled by default for this core grid because it
reduced MFU in the focused pass. `EP>1` should be used only as a memory fallback
for rows that cannot fit EP1 under clean dropless routing; the current A100
evidence classifies those rows as systems-limited rather than architecture-
optimal.

Nsight validation of the previously recovered EP1 rows confirms the remaining
bottleneck is kernel mix, not EP all-to-all. The later clean MBS expansion pass
then improved B/E16 and D/E4 without changing the policy.

| row | clean MFU source of truth | Nsight profiled MFU | main CUDA kernel split |
| --- | ---: | ---: | --- |
| D/E4 EP1 MBS4 | 35.43% | 31.82% | GEMM 41.9%, copy/misc 15.7%, NCCL 10.9%, elementwise 10.6%, attention 10.4% |
| B/E16 EP1 MBS16 | 34.51% | 32.17% | GEMM 40.6%, copy/misc 17.9%, elementwise 12.6%, attention 11.9%, NCCL 4.3% |
| A/E32 EP1 MBS30 | 30.66% | 28.02% | GEMM 35.3%, copy/misc 15.4%, elementwise 14.5%, attention 10.3%, NCCL 8.6% |

The Nsight rows include trace/export overhead and should not replace the clean
promotion metrics. Current promoted clean rows are D/E4 MBS7 at 39.33% MFU,
B/E16 MBS18 at 35.18% MFU, and A/E32 MBS30 at 30.66% MFU.
