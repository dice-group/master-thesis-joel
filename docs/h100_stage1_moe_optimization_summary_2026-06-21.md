# H100 Stage 1 MoE Optimization Summary

Date: 2026-06-21

This note records the durable changes behind the Stage 1 H100 optimization loop
for the fixed multilingual MoE scaling-law grid. The scientific recipe was kept
fixed: A-D ladders, `E={1,4,16,32}`, K200 64k tokenizer/data path, sequence
length 2048, Switch-style top-1 near-dropless MoE.

## Result

The measured Stage 1 estimate improved from `4239.9` to `3403.0` logical H100
GPU-hours, saving about `837` H100-hours (`19.7%`).

| Group | Before H100h | Current H100h | Saved |
| --- | ---: | ---: | ---: |
| E1 | 552.2 | 555.3 | -3.1 |
| E4 | 762.0 | 741.2 | 20.8 |
| E16 | 1098.2 | 883.9 | 214.3 |
| E32 | 1827.5 | 1222.5 | 605.0 |
| Total | 4239.9 | 3403.0 | 836.9 |

## Main MFU Improvements

The largest gains came from the E16/E32 MoE rows, especially D/E32, D/E16, and
C/E32. Dense was already healthy and stayed mostly unchanged.

| Row | Before MFU | Current MFU | Change | Main change |
| --- | ---: | ---: | ---: | --- |
| A/E16 | 19.45% | 27.37% | +7.92 pp | Clean MBS64/GBS256 row |
| D/E16 | 17.75% | 25.13% | +7.38 pp | EP2 GBS256 plus precision-aware optimizer |
| A/E32 | 15.44% | 24.26% | +8.82 pp | Clean EP1 MBS64 row |
| B/E32 | 17.82% | 21.00% | +3.18 pp | Stable EP1 MBS16 baseline selected |
| C/E32 | 16.18% | 19.61% | +3.43 pp | EP2 alltoall overlap plus GBS256 |
| D/E32 | 10.47% | 17.65% | +7.18 pp | EP4 MBS8, precision-aware optimizer, selective `moe_act` recompute |

E4 improved only modestly:

| Row | Before MFU | Current MFU | Change |
| --- | ---: | ---: | ---: |
| A/E4 | 27.95% | 29.00% | +1.05 pp |
| B/E4 | 28.30% | 29.52% | +1.22 pp |
| C/E4 | 28.87% | 30.47% | +1.60 pp |
| D/E4 | 30.95% | 31.22% | +0.27 pp |

## Crucial Repo Changes

The performance improvement is mostly encoded in
`configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml`:

- Added bounded H100 optimization stages from transport validation through
  Phase4C cleanup.
- Added memory-safe selected rows for D/E16, D/E32, C/E32, A/E16, A/E32, and
  lower-risk dense/E4 cleanup.
- Kept short-job caps (`00:20:00`) and near-dropless MoE overrides:
  `model.moe_expert_capacity_factor=null` and
  `model.moe_pad_expert_input_to_capacity=false`.
- Added controlled systems knobs where they helped, especially EP overlap,
  precision-aware optimizer, and selective recompute for D/E32.

The config changes only became reliable because the measurement and selection
tooling was tightened:

- `run_bridge_scaling_matrix.py`
  - materializes `{row_root}` env templates correctly;
  - records `BRIDGE_THROUGHPUT_WINDOW_SIZE`;
  - classifies cancelled Slurm logs before accepting metrics as `ok`;
  - adds timeouts for Nsight stats/phase classification.
- `metrics.py` and `summarize_bridge_throughput.py`
  - compute final-window throughput;
  - report p90/p99, step-time CV, and MoE token-drop metrics.
- `check_h100_moe_phase01.py`
  - validates Phase -1 transport, memory gates, CV gates, drop/dropless
    evidence, and phase-specific optimization decisions.
- `select_thesis_h100_local_configs.py`
  - selects production candidates by proposal MFU, memory, CV, MoE drop health,
    and per-GPU throughput.
- `recompute_h100_scaling_budget.py`
  - excludes Nsys diagnostic rows, unstable rows, and memory-gated rows;
  - computes EP2/EP4 logical GPU-hours from `tok/s/GPU` without double-counting
    GPU count.

## Current Lock State

Near-term locked configs: `10 / 16`.

Locked:

```text
A/E16, A/E32, B/E16, B/E32, C/E1, C/E16, C/E32, D/E1, D/E16, D/E32
```

Remaining strict planning-gate misses:

```text
A/E1, A/E4, B/E1, B/E4, C/E4, D/E4
```

These remaining rows are not the main budget risk. The measured budget is
already at the target, so additional E4/dense work should be an explicit,
bounded follow-up rather than an automatic broad sweep.

## Evidence Artifacts

Generated run outputs are intentionally ignored under `outputs/`, but these
paths contain the latest local evidence in the current workspace:

```text
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/locked_configs_near_term/locked_h100_local_core_configs.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/budget/h100_scaling_law_gpu_hour_budget.md
outputs/pipeline_runs/h100_moe_goal_loop_phase01_20260621/analysis/h100_moe_phase4c_dense_e4_cleanup_check.md
```
