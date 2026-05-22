# 150M MoE Local Proof Readiness

## Long-Term Goal

The local proof sweep exists to identify which massively multilingual MoE configurations are stable and promising enough to move to longer local curves and then cluster-scale pretraining.

For this readiness step, "ready" means every planned 150M MoE `health_50m` run:

- trains to 50M tokens;
- writes a checkpoint;
- has finite loss with zero skipped and NaN iterations;
- logs MoE load-balancing metrics;
- has parsed loss, throughput, and MFU in the local proof reports.

## Current Scope

This document covers only the `150M` MoE `health_50m` readiness gate. It does not include the `500M` curve phase or the `2B` anchor phase.

The active configuration set is:

- `N_act_target = 150M`;
- `K in {12, 72, 200}`;
- `R in {8, 16, 32}`;
- top-k `1` for the main grid;
- top-k `2` and `4` for the targeted `K in {72, 200}`, `R in {16, 32}` ablation.

## Operational Rules

- Use `scripts/run_local_proof_sweep.py` with status locking before running GPU0 and GPU1 concurrently.
- Use `--n-act-target 150000000 --moe-only --skip-passed` for the readiness queue.
- Keep generated configs under `configs/generated/local_proof/` reproducible and untracked.
- Refresh `reports/local_proof/150m_moe_readiness.md` after every completed run.

## Known Fallbacks

- 150M dense uses micro-batch 8.
- 150M MoE R8/R16 uses micro-batch 4.
- 150M MoE R32 uses micro-batch 2 because R32 at micro-batch 4 OOMed on the 64k-vocabulary fused loss buffer.
- If R32 still OOMs at micro-batch 2, retry only the affected config with fused cross entropy disabled before dropping the run.
