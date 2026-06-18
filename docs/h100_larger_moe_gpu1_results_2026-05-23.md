# H100 Larger MoE GPU1 Results - 2026-05-23

## Conclusion

The best single-H100 row so far is the larger 4-expert top-1 MoE at MBS3 with
safe transformer kernel fusions enabled:

- shape: hidden 1536, 24 layers, dense FFN 4096, expert FFN 8192, 4 experts, top-k 1
- parallelism: TP=1, PP=1, EP=1, CP=1
- precision/fusions: FP8 delayed scaling, grouped GEMM, permute fusion,
  bias-dropout fusion, persistent layernorm, RoPE fusion, masked-softmax
  fusion, TE cross entropy, gradient accumulation fusion, attention auto
- confirmed throughput: 126.56 TFLOP/s/GPU
- confirmed MFU: 16.74% of 756 TFLOP/s H100 bf16 peak
- tokens/s: 22,141.54
- memory: 73.648 GB max allocated, 74.805 GB max reserved

This improves over the best 600M-active sanity row, but it is still far from
the 30% MFU target. The remaining gap is not a small-flag problem: this shape
is already memory-edge at MBS3 and still not producing enough efficient GEMM
occupancy to reach roughly 227 TFLOP/s/GPU.

## Fit Screen

| Candidate | Result | TFLOP/s/GPU | MFU | tok/s | Step ms | Max alloc GB | Max reserved GB | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| h1536/l24/e4/MBS1 | pass | 62.50 | 8.27% | 10,985.28 | 2,982.9 | 57.972 | 58.345 | Fits but too little work per step. |
| h1536/l24/e4/MBS2 | pass | 95.90 | 12.69% | 16,862.91 | 3,886.4 | 67.276 | 67.790 | Useful improvement. |
| h1536/l24/e4/MBS3 | pass | 115.60 | 15.29% | 20,338.06 | 4,833.5 | 76.589 | 78.876 | Best short fit row. |
| h1536/l24/e4/MBS3 confirm 40 | pass | 113.47 | 15.01% | 19,760.00 | 4,974.9 | 76.590 | 78.893 | Best confirmed row; 7 counted windows. |
| h1536/l24/e4/MBS3 safe fusions confirm 40 | pass | 126.56 | 16.74% | 22,141.54 | 4,439.8 | 73.648 | 74.805 | Current best row; elementwise reduced by safe fusions. |
| h1536/l24/e6/MBS1 | pass | 51.60 | 6.83% | 9,077.76 | 3,609.7 | 79.732 | 80.071 | More experts add memory pressure without improving active compute. |
| h1536/l24/e6/MBS2 | OOM | n/a | n/a | n/a | n/a | n/a | n/a | OOM in TE unfused attention; tried to allocate 384 MiB with ~326 MiB free. |

## Profiling Notes

The MBS3 PyTorch-profiler row completed but is not a valid throughput number:

- profiler row: 67.45 TFLOP/s/GPU, 8.92% MFU
- clean confirmed row: 113.47 TFLOP/s/GPU, 15.01% MFU
- profiler overhead: about 40% throughput reduction

Nsight Systems is now available and produced actionable kernel-family summaries.
See `docs/h100_larger_moe_elementwise_profile_2026-05-23.md`.

## Stack Checks

- `nsys`: available from `/local/joeldag/.local/bin/nsys`.
- Transformer Engine: `2.6.0.post1` in the active `bridge-train` venv.
- Router fusion: still blocked. Importing
  `transformer_engine.pytorch.fused_topk_with_score_function` fails, and
  Megatron raises `ValueError: fused_topk_with_score_function is not available`.

## Bottleneck Interpretation

- Works well: increasing active arithmetic intensity from the 600M row to
  h1536/l24/e4/MBS3 raises confirmed MFU from 9.42% to 15.01%, and safe
  transformer fusions raise it further to 16.74%.
- Not efficient enough: even the best row remains well below the target GEMM
  share implied by 30% MFU. The H100 is still underfed relative to peak.
- Memory-bound, but improved: the original h1536/l24/e4/MBS3 row reserved
  78.893 GB; the safe-fusion row reserves 74.805 GB. MBS4 may now be worth a
  bounded fit probe, but attention remains a larger confirmed kernel share.
- Bad direction: h1536/l24/e6 worsens throughput and consumes almost all memory
  at MBS1; fewer/larger active experts are better on one GPU.
- Still blocked: router fusion cannot be used until the TE/Megatron-Core stack
  exposes the fused top-k API.

## Next Experiments

1. Keep `h1536/l24/e4/MBS3/FP8/kernel_fusions` as the current single-H100
   baseline.
2. Fix attention backend selection next; attention is now the largest
   non-elementwise target under Nsight.
3. Fix the TE fused top-k symbol mismatch before enabling router fusion.
4. Try memory-saving variants only if they enable MBS4:
   selective recompute for attention/logits, fused CE behavior, or optimizer
   memory reductions.
5. For higher MFU, increase arithmetic intensity further in ways that do not
   increase resident expert memory too much: fewer experts, larger active FFN,
   or more dense layers if memory allows.
