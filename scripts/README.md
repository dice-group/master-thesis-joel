# Scripts

Cluster-side helpers. Experiment logic lives in `src/multilingual_megatron/`; these scripts only
set up environments, check GPUs and launch jobs.

| Folder | Contents |
|---|---|
| `env/` | Create the `bridge-train` environment and build the H100 DeepEP/HybridEP stack |
| `preflight/` | GPU and communication checks before Stage 2 runs (DeepEP, grouped GEMM, continuation health) |
| `slurm/` | SLURM launchers for Stage 1 benchmarks, the larger-model cooldown and Stage 2 production runs |

Cluster accounts and paths come from the profiles in `configs/`, not from these scripts.
