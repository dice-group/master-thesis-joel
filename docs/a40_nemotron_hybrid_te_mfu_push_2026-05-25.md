# A40 Nemotron Hybrid TE MFU Push - 2026-05-25

## Purpose

Focus the next architecture tuning wave on a Nemotron-style hybrid architecture and try to move it from the previous weak diagnostic range toward the same performance tier as Kimi/Qwen, with a target of `>35% MFU` on A40.

Previous evidence in this repo showed the older `nemotron_hybrid` rows as diagnostic only: around `9-10% MFU` or `no_metrics`. The new wave switches to a Transformer Engine backed hybrid stack and uses a more GEMM-heavy hybrid pattern before deeper tuning.

## Recipe Change

- New family: `nemotron_hybrid_te`
- Builder: `nemotron_hybrid_te`
- Model provider: `MambaModelProvider`
- Hybrid stack: Megatron Core `hybrid_stack_spec` with Transformer Engine components
- Layer pattern: repeated `M-*-`, meaning Mamba, MLP, attention, MLP
- Attention: `transformer_impl=transformer_engine`, `attention_backend=auto`
- Profiling: Nsight full capture on ranks `[0,1,2]`

This is a compute-optimized local Nemotron hybrid proxy, not a full Nemotron 3 Super LatentMoE import.

## Submitted Rows

Output root:

```text
outputs/pipeline_runs/a40_nemotron_hybrid_te_mfu_push_20260525
```

Common run settings:

```text
partition=gpu_a40, seq_len=2048, train_iters=64, warmup_iters=16, log_interval=8,
bf16, distributed optimizer on, gradient accumulation fusion on, CE fusion off,
cuda_graph_impl=none, apply_rope_fusion=false, sequence_parallel=false,
NVTE_FLASH_ATTN=0, NVTE_FUSED_ATTN=1, NVTE_UNFUSED_ATTN=0
```

| Job | Variant | Scale | GPUs | TP | DP | MBS | GBS | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `1726610` | `nemotron_te_300m_g3_mbs4_gbs144` | 300M | 3 | 1 | 3 | 4 | 144 | ok, `54.43% MFU` |
| `1726612` | `nemotron_te_300m_g3_mbs8_gbs288` | 300M | 3 | 1 | 3 | 8 | 288 | ok, `56.90% MFU` |
| `1726611` | `nemotron_te_600m_g3_mbs1_gbs72` | 600M | 3 | 1 | 3 | 1 | 72 | ok, `57.02% MFU` |
| `1726613` | `nemotron_te_600m_g3_mbs2_gbs144` | 600M | 3 | 1 | 3 | 2 | 144 | best sweep row, `63.70% MFU` |
| `1726614` | `nemotron_te_600m_g6_tp2_mbs2_gbs192` | 600M | 6 | 2 | 3 | 2 | 192 | blocked by Triton cache race |
| `1726615` | `nemotron_te_1b3_g6_tp2_mbs1_gbs96` | 1.3B | 6 | 2 | 3 | 1 | 96 | ok, `44.14% MFU` |
| `1726616` | `nemotron_te_1b3_g9_tp3_mbs1_gbs144` | 1.3B | 9 | 3 | 3 | 1 | 144 | failed config |

## Early Finding

The A40 MFU target was met. Best row:

```text
nemotron_te_600m_g3_mbs2_gbs144: 78.2k tok/s, 3771.55 ms/step, 95.36 TFLOP/s/GPU, 63.70% MFU, 7.62 GB max allocated
```

`1726616` failed during model construction because `vocab_size=64000` is not divisible by `TP=3`. This is a configuration divisibility failure, not a memory or performance result. Do not interpret it as a Nemotron hybrid throughput failure.

For TP3, use a divisible vocab size such as `64002` or avoid TP3. For this wave, TP1/TP2 rows are the viable rows.

`1726614` failed before useful metrics due to a shared Triton cache race:

```text
FileNotFoundError: ~/.triton/cache/.../_chunk_state_fwd_kernel.cubin
```

Future multi-node or TP2 Mamba rows should set a per-row `TRITON_CACHE_DIR`.

## Targeted Best-Row Profile

Because full Nsight capture produced oversized post-run exports, the best row was rerun as `1726621` with `nsys_capture_range=cudaProfilerApi`, rank 0 only, and `TRITON_CACHE_DIR={row_root}/triton_cache`.

Targeted row:

```text
nemotron_te_600m_g3_mbs2_gbs144_targeted_profile:
79.1k tok/s, 3726.6 ms/step, 87.92 TFLOP/s/GPU, 58.73% MFU, 7.62 GB max allocated
```

Nsight bucket summary for the targeted row:

```text
GEMM:          48.12-49.61%
Elementwise:   15.84-15.99%
Other:          8.82-10.17%
Communication: 7.98%
Reduction/norm: 6.36%
Copy/memory:    5.87%
Attention:      5.53%
```

Main profiler read: the row is GEMM-heavy and uses fused cuDNN/SDPA attention; the next local bottleneck is elementwise/reduction overhead, not attention fallback.

## Collection Commands

Refresh Slurm status:

```bash
squeue -j 1726610,1726611,1726612,1726613,1726614,1726615,1726616 -o '%.18i %.9P %.30j %.8u %.2t %.10M %.10l %.6D %R'
```

Collect completed rows:

```bash
python3 pipeline_tools/run_bridge_scaling_matrix.py \
  --stage nemotron_hybrid_te_mfu_push \
  --collect-existing \
  --parallelism 4 \
  --max-gpus 9 \
  --output-root outputs/pipeline_runs/a40_nemotron_hybrid_te_mfu_push_20260525 \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml
```

Check errors:

```bash
rg -n "Traceback|OutOfMemory|out of memory|CUDA error|NCCL|RuntimeError|AssertionError|FAILED|CANCELLED|returned non-zero" \
  outputs/pipeline_runs/a40_nemotron_hybrid_te_mfu_push_20260525 -g '*.log'
```

Profiler outputs are under each row's `runs/nsys/` directory. Convert with the existing hotspot summarizer once `.nsys-rep` files are complete.

## Next Decisions

Promote only rows that produce clean MFU metrics and healthy profiles. The target profile should move toward:

- GEMM-heavy execution, preferably `>35-40%`
- copy/memory and elementwise well below the previous broken MLA/GLM range
- no dominant softmax or layout-copy fallback
- communication not dominant for TP2 rows

If the best row is still below `30% MFU`, next tuning should try:

- increase MBS on the best-fitting 300M/600M rows
- make the pattern more GEMM-heavy by increasing MLP frequency
- test TP1 larger hidden shape before TP2/TP3 scale-out
- only revisit CUDA graphs after a healthy kernel mix is confirmed
