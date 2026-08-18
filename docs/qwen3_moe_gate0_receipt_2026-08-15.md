# Qwen3 MoE Gate-0 hardware receipt — 2026-08-15

**Holder:** `2438755` (`gpu[1013,1018]`), captured at 16:37--16:39 UTC through
PAM-adopted read-only SSH. No Slurm step was created and no GPU workload was
running.

## Commands captured

On the allocated nodes: `nvidia-smi --query-gpu=...`, `nvidia-smi -q -d
PERFORMANCE,CLOCK,POWER,MEMORY,ECC`, `nvidia-smi topo -m`, `nvidia-smi nvlink
-s`, `numactl -H`, `lspci -tv`, `ibdev2netdev`, and `ibv_devinfo`.

## Evidence and decision

- Both nodes have four `NVIDIA Corporation GH100 [H100 SXM5 94GB] (rev a1)`
  devices. Each reports 95,830 MiB visible memory, 700 W default/max power
  limit, and a 1,980 MHz maximum SM clock.
- `nvidia-smi topo -m` reports `NV6` for **every** local GPU pair on each node;
  every NVLink is active at 26.562 GB/s. This is a four-GPU local NVLink
  domain, not two isolated GPU pairs.
- GPU0/1 are NUMA-0-affine and GPU2/3 are NUMA-1-affine. The runtime already
  requests socket-local CPU binding; retain it in the matched phases.
- Driver/CUDA at capture: 595.71.05 / CUDA 13.2. All GPUs were idle in P0 with
  no volatile ECC errors, no uncorrectable aggregate errors, and no pending
  repairs. GPU0 has one historical aggregate *correctable* DRAM ECC event;
  recheck it before a long production run.
- Four active InfiniBand HCAs were present (`mlx5_0`, `mlx5_3`, `mlx5_4`,
  `mlx5_5`); this is consistent with the previously selected LOC DP2 policy.

**Decision:** retain
`NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=4`. Do not run the expert plan's
domain-width-2 or EP2/EDP2 branches on this hardware. The first eligible
candidate is the telemetry-on, SM24, plain EP-overlap change only.

## MFU denominator

The NVIDIA NeMo DGX-H100 Qwen3 MoE reference uses 989 TFLOP/s/GPU for BF16
H100 MFU accounting, while the existing study receipts use 989.5. The new
matched campaign retains 989.5 for direct comparability and records this
0.05-percent convention difference. This receipt confirms SXM5 hardware; it
does not convert the one-node diagnostic into a production or eight-GPU result.

Reference: [NVIDIA NeMo AutoModel performance summary](https://docs.nvidia.com/nemo/automodel/performance/performance-summary).
