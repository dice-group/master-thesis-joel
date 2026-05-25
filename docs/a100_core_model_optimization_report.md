# A100 Core Model MFU Optimization Report

This report is dataset-independent. It promotes one A100 training layout per
`(ladder, E)` for the 4 x 4 thesis Switch/SwiGLU core-model grid.

Promotion policy: prefer dropless MoE routing; use `capacity_factor=1.0`
without expert-input padding only as the first fallback and report drop
metrics. Lower capacity factors are diagnostics only.

## Promoted Layouts

| ladder | E | scale | status | TP/PP/CP/EP/ETP | DP/EDP | MBS | GBS | seq | capacity | MFU % | TFLOP/s/GPU | tok/s/GPU | step ms | memory alloc/reserved | drop metrics |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| A | 1 | `thesis_a_e1` | ok | 1/1/1/1/1 | 4/4 | 16 | 128 | 2048 | dense | 37.64 | 117.43 | 286183.41 | 229.0 | 12.25/15.739 GB | n/a |
| A | 4 | `thesis_a_e4` | ok | 1/1/1/1/1 | 4/4 | 16 | 256 | 2048 | dropless | 30.71 | 95.83 | 233473.46 | 561.4 | 14.396/17.494 GB | not logged |
| A | 16 | `thesis_a_e16` | ok | 1/1/1/1/1 | 4/4 | 32 | 512 | 2048 | dropless | 31.42 | 98.04 | 239008.02 | 1096.8 | 30.229/35.966 GB | not logged |
| A | 32 | `thesis_a_e32` | ok | 1/1/1/1/1 | 4/4 | 24 | 384 | 2048 | dropless | 29.2 | 91.12 | 221955.30 | 885.8 | 29.964/31.283 GB | not logged |
| B | 1 | `thesis_b_e1` | ok | 1/1/1/1/1 | 4/4 | 16 | 256 | 2048 | dense | 45.19 | 140.99 | 146867.61 | 892.45 | 21.853/24.568 GB | n/a |
| B | 4 | `thesis_b_e4` | ok | 1/1/1/1/1 | 4/4 | 16 | 256 | 2048 | dropless | 35.49 | 110.73 | 115258.53 | 1137.2 | 27.822/29.247 GB | not logged |
| B | 16 | `thesis_b_e16` | ok | 1/1/1/1/1 | 4/4 | 8 | 256 | 2048 | dropless | 29.68 | 92.61 | 97939.18 | 1338.3 | 31.319/34.863 GB | not logged |
| B | 32 | `thesis_b_e32` | ok | 1/1/1/2/1 | 4/2 | 4 | 256 | 2048 | dropless | 16.03 | 50.0 | 52345.05 | 2504.0 | 26.955/30.444 GB | not logged |
| C | 1 | `thesis_c_e1` | ok | 1/1/1/1/1 | 4/4 | 8 | 128 | 2048 | dense | 47.51 | 148.22 | 77824.49 | 842.1 | 21.034/22.511 GB | n/a |
| C | 4 | `thesis_c_e4` | ok | 1/1/1/1/1 | 4/4 | 8 | 128 | 2048 | dropless | 36.69 | 114.47 | 60044.89 | 1091.45 | 31.379/31.923 GB | not logged |
| C | 16 | `thesis_c_e16` | ok | 1/1/1/2/1 | 4/2 | 2 | 128 | 2048 | dropless | 15.72 | 49.03 | 26537.63 | 2469.55 | 30.836/32.571 GB | not logged |
| C | 32 | `thesis_c_e32` | ok | 1/1/1/4/1 | 4/1 | 2 | 128 | 2048 | dropless | 14.35 | 44.78 | 23508.56 | 2787.75 | 31.707/34.219 GB | not logged |
| D | 1 | `thesis_d_e1` | ok | 1/1/1/1/1 | 4/4 | 4 | 64 | 2048 | dense | 48.08 | 150.02 | 44564.12 | 735.3 | 21.63/23.056 GB | n/a |
| D | 4 | `thesis_d_e4` | ok | 1/1/1/1/1 | 4/4 | 2 | 64 | 2048 | dropless | 26.12 | 81.5 | 24437.32 | 1340.9 | 33.12/34.003 GB | not logged |
| D | 16 | `thesis_d_e16` | ok | 1/1/1/4/1 | 4/1 | 1 | 64 | 2048 | dropless | 11.05 | 34.46 | 10170.24 | 3221.95 | 31.251/33.97 GB | not logged |
| D | 32 | `thesis_d_e32` | ok | 1/1/1/8/1 | 8/1 | 1 | 64 | 2048 | dropless | 8.86 | 27.66 | 8571.73 | 1911.4 | 31.812/34.819 GB | not logged |

## Recommended Commands

Use the matrix driver and the generated per-row profile for exact reruns.

| scale | stage | variant | generated config | profile | row root |
| --- | --- | --- | --- | --- | --- |
| `thesis_a_e1` | `first_wave_a_e1_e4_clean_profile` | `dense_clean_mbs16` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_a_e1_e4_clean_profile/thesis_switch_swiglu/thesis_a_e1/g4/dense_clean_mbs16/scaling_config.json` | `scaling_first_wave_a_e1_e4_clean_profile_thesis_switch_swiglu_thesis_a_e1_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_a_e1_e4_clean_profile/thesis_switch_swiglu/thesis_a_e1/g4/dense_clean_mbs16` |
| `thesis_a_e4` | `a_e4_ep1_batch_nextpass` | `ep1_clean_mbs16_gbs256` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/a_e4_ep1_batch_nextpass/thesis_switch_swiglu/thesis_a_e4/g4/ep1_clean_mbs16_gbs256/scaling_config.json` | `scaling_a_e4_ep1_batch_nextpass_thesis_switch_swiglu_thesis_a_e4_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/a_e4_ep1_batch_nextpass/thesis_switch_swiglu/thesis_a_e4/g4/ep1_clean_mbs16_gbs256` |
| `thesis_a_e16` | `e16_e32_batch_scale` | `a_e16_ep1_mbs32_gbs512` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_a_e16/g4/a_e16_ep1_mbs32_gbs512/scaling_config.json` | `scaling_e16_e32_batch_scale_thesis_switch_swiglu_thesis_a_e16_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_a_e16/g4/a_e16_ep1_mbs32_gbs512` |
| `thesis_a_e32` | `e16_e32_recovery_next` | `a_e32_ep1_mbs24_gbs384` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_recovery_next/thesis_switch_swiglu/thesis_a_e32/g4/a_e32_ep1_mbs24_gbs384/scaling_config.json` | `scaling_e16_e32_recovery_next_thesis_switch_swiglu_thesis_a_e32_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_recovery_next/thesis_switch_swiglu/thesis_a_e32/g4/a_e32_ep1_mbs24_gbs384` |
| `thesis_b_e1` | `first_wave_b_e1_e4_clean_profile` | `dense_clean_mbs16` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e1/g4/dense_clean_mbs16/scaling_config.json` | `scaling_first_wave_b_e1_e4_clean_profile_thesis_switch_swiglu_thesis_b_e1_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e1/g4/dense_clean_mbs16` |
| `thesis_b_e4` | `first_wave_b_e1_e4_clean_profile` | `moe_ep1_clean_mbs16` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e4/g4/moe_ep1_clean_mbs16/scaling_config.json` | `scaling_first_wave_b_e1_e4_clean_profile_thesis_switch_swiglu_thesis_b_e4_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/first_wave_b_e1_e4_clean_profile/thesis_switch_swiglu/thesis_b_e4/g4/moe_ep1_clean_mbs16` |
| `thesis_b_e16` | `e16_e32_batch_scale` | `b_e16_ep1_mbs8_gbs256` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_b_e16/g4/b_e16_ep1_mbs8_gbs256/scaling_config.json` | `scaling_e16_e32_batch_scale_thesis_switch_swiglu_thesis_b_e16_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_b_e16/g4/b_e16_ep1_mbs8_gbs256` |
| `thesis_b_e32` | `e16_e32_batch_scale` | `b_e32_ep2_mbs4_gbs256` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_b_e32/g4/b_e32_ep2_mbs4_gbs256/scaling_config.json` | `scaling_e16_e32_batch_scale_thesis_switch_swiglu_thesis_b_e32_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_b_e32/g4/b_e32_ep2_mbs4_gbs256` |
| `thesis_c_e1` | `c_d_e1_e4_safe_profile` | `c_dense_clean_mbs8_gbs128` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_c_e1/g4/c_dense_clean_mbs8_gbs128/scaling_config.json` | `scaling_c_d_e1_e4_safe_profile_thesis_switch_swiglu_thesis_c_e1_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_c_e1/g4/c_dense_clean_mbs8_gbs128` |
| `thesis_c_e4` | `c_d_e1_e4_safe_profile` | `c_moe_ep1_clean_mbs8_gbs128` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_c_e4/g4/c_moe_ep1_clean_mbs8_gbs128/scaling_config.json` | `scaling_c_d_e1_e4_safe_profile_thesis_switch_swiglu_thesis_c_e4_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_c_e4/g4/c_moe_ep1_clean_mbs8_gbs128` |
| `thesis_c_e16` | `e16_e32_batch_scale` | `c_e16_ep2_mbs2_gbs128` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_c_e16/g4/c_e16_ep2_mbs2_gbs128/scaling_config.json` | `scaling_e16_e32_batch_scale_thesis_switch_swiglu_thesis_c_e16_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_c_e16/g4/c_e16_ep2_mbs2_gbs128` |
| `thesis_c_e32` | `e16_e32_batch_scale` | `c_e32_ep4_mbs2_gbs128` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_c_e32/g4/c_e32_ep4_mbs2_gbs128/scaling_config.json` | `scaling_e16_e32_batch_scale_thesis_switch_swiglu_thesis_c_e32_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/e16_e32_batch_scale/thesis_switch_swiglu/thesis_c_e32/g4/c_e32_ep4_mbs2_gbs128` |
| `thesis_d_e1` | `c_d_e1_e4_safe_profile` | `d_dense_clean_mbs4_gbs64` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_d_e1/g4/d_dense_clean_mbs4_gbs64/scaling_config.json` | `scaling_c_d_e1_e4_safe_profile_thesis_switch_swiglu_thesis_d_e1_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/c_d_e1_e4_safe_profile/thesis_switch_swiglu/thesis_d_e1/g4/d_dense_clean_mbs4_gbs64` |
| `thesis_d_e4` | `d_e4_ep1_low_mbs_recovery` | `ep1_clean_mbs2_gbs64` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/d_e4_ep1_low_mbs_recovery/thesis_switch_swiglu/thesis_d_e4/g4/ep1_clean_mbs2_gbs64/scaling_config.json` | `scaling_d_e4_ep1_low_mbs_recovery_thesis_switch_swiglu_thesis_d_e4_g4` | `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study/outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260525/d_e4_ep1_low_mbs_recovery/thesis_switch_swiglu/thesis_d_e4/g4/ep1_clean_mbs2_gbs64` |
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
| `b_e16_ep1_mbs4_gbs128` | 1/1/1/1/1 | 4 | 20.66 | 270726.01 | lower MFU |
| `b_e16_ep1_mbs2_gbs64` | 1/1/1/1/1 | 2 | 11.55 | 151809.13 | lower MFU |

### `thesis_b_e32`

| variant | TP/PP/CP/EP/ETP | MBS | MFU % | tok/s | reason |
| --- | --- | ---: | ---: | ---: | --- |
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
| `ep1_cf100_clean_mbs4_gbs64` | 1/1/1/1/1 | 4 | 40.11 | 154666.35 | near tie; simpler promoted layout preferred |
| `ep1_cf100_clean_mbs2_gbs64` | 1/1/1/1/1 | 2 | 27.19 | 104017.14 | near tie; simpler promoted layout preferred |
| `ep1_profile_mbs2_gbs64` | 1/1/1/1/1 | 2 | 22.93 | 93130.6 | lower MFU |
| `ep4_clean_mbs2_gbs64` | 1/1/1/4/1 | 2 | 21.84 | 83014.76 | more EP/NCCL exposure unless clearly faster |
| `ep2_clean_mbs2_gbs64` | 1/1/1/2/1 | 2 | 20.45 | 77699.92 | lower MFU |
| `ep2_profile_mbs2_gbs64` | 1/1/1/2/1 | 2 | 17.68 | 68649.24 | lower MFU |
| `ep4_profile_mbs2_gbs64` | 1/1/1/4/1 | 2 | 17.17 | 68563.06 | more EP/NCCL exposure unless clearly faster |
| `ep1_clean_mbs1_gbs64` | 1/1/1/1/1 | 1 | 15.18 | 57363.18 | lower MFU |


## Profiling Gate

Profile only promoted or near-promoted rows: one dense winner, best E4,
best E16, best E32, and every promoted row below 30% MFU. Profiler rows
are attribution evidence only; clean non-profiler rows remain the MFU
source of truth.
