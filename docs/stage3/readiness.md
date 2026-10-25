# Stage 3 readiness goal

Goal (set 2026-10-25): every Stage 3 family trains, resumes, evaluates and
logs correctly, verified on GPU, and runs at **≥22% MFU (target 25%)** on a
full H100 node before any comparison run (P1a onwards) is submitted.

MFU = attention-inclusive model FLOPs per second per GPU (Bridge's
`MODEL_TFLOP/s/GPU`) divided by 989 TFLOP/s (H100 SXM dense BF16). Engram
table lookups count as zero FLOPs. Stage 2 reached ~16.8% on the same
definition (`research/training_efficiency_report.md`).

## G1. Single GPU: correctness

| Check | Status |
|---|---|
| Recipe builds for dense, qwen3moe, moe, latent_moe; parameter count equals the ledger | done 2026-10-25 (dense exact; MoE ledger fixed: expert bias is a buffer) |
| Trunk 50 steps: loss falls, no NaN, checkpoint saves | done for all four (step-50 loss: dense 8.39, moe 8.44, qwen3moe 8.52, latent_moe 8.52) |
| Cooldown branch resumes the trunk checkpoint and decays LR | done for all four (val drops 0.13-0.20 over 13 cooldown steps) |
| BPB eval on the cooled branch writes `byte_validation_result.json` | done for moe (3.40 macro BPB, ~490 languages, 15 min on 1 GPU); same path for all families |
| Optimizer groups: matrices on Muon; embedding, norms, router on Adam; embedding at `decoupled_lr` | done: router tagged pre-wrap → FusedAdam at 3e-3, wd 0 (`[study_optimizer_groups]` log line) |
| Engram hashing GPU == CPU bit-exact | done (1.9 ms per 16×4096 batch) |
| Eval harness reproduces a Stage 2 byte-validation result within 1e-4 BPB | pending |

## G2. Full node (8×H100): correctness at scale

| Check | Status |
|---|---|
| Every family at R1 and R2 with DP=8 and with EP>1; loss matches 1-GPU run within noise | pending |
| `overlap_grad_reduce` / `overlap_param_gather` with DP>1 (no missing-grad failure) | pending |
| Checkpoint saved at one parallel layout resumes at another | pending |
| nsys on all ranks: rank-0 idle within ±5% of the others | pending |

## G3. Efficiency: ≥22% MFU per family on the node

| Lever | Status |
|---|---|
| Profile step breakdown (fwd/bwd, optimizer incl. Muon Newton–Schulz, dispatch, idle) | done on 1 GPU (nsys): latent was GPU-busy 22% (host-bound on TE's per-expert Python), moe 62% with ~26% of GPU time in the FP32 131k-vocab CE |
| Micro-batch size, recompute off, fused kernels (permute, router, CE, RoPE, SwiGLU) | done: recipe defaults `cross_entropy_fusion_impl="te"`, SwiGLU/RoPE/router fusion, MBS 8 (latent 4 is within 4%); losses match to 4-5 digits |
| Distributed optimizer and comm overlap (grad reduce, param gather, MoE a2a overlap) | pending |
| Expert parallel / dispatcher choice (alltoall, DeepEP, HybridEP) per rung | pending |
| Muon cost: batched Newton–Schulz over expert matrices | done: `PROOF_MUON_BATCHED_NS=1`, optimizer 569 → 130 ms (moe R1), loss identical to the original |
| Expert linears without per-expert host work | done: `models/moe/grouped_experts.py` (`model.expert_backend="torch"`, default): one stacked weight + `torch._grouped_mm`; moe 1.83 → 1.00 s, latent 10.3 → 1.98 s, loss equal to TE |
| TE CUTLASS grouped GEMM (`NVTE_USE_CUTLASS_GROUPED_GEMM=1`) | measured for the TE backend: moe 3.16 → 2.36 s; superseded by the torch backend |
| CUDA graphs for the dense parts where supported | pending |
| Custom configs or runtime patches in `runtime_patches.py` where Bridge defaults are insufficient (no Megatron-LM edits) | as needed |

Each lever's measured effect goes into `runtime_otus_h100_v1.json` (or a
per-rung runtime profile) with the receipt, so all comparison runs share it.

## Baseline measurements

| Date | Run | GPUs | TFLOP/s/GPU | MFU | tok/s/GPU |
|---|---|---|---|---|---|
| 2026-10-25 | moe R1, MBS 4, GBS 32, original Muon | 1 | 46 | 4.7% | ~32k |
| 2026-10-25 | dense R1, MBS 4, batched Muon | 1 | 192 | 19.5% | ~134k |
| 2026-10-25 | moe R1, MBS 4, batched Muon | 1 | 59 | 6.0% | ~41k |
| 2026-10-25 | moe R1, MBS 8, batched Muon | 1 | 66 | 6.7% | ~46k |
| 2026-10-25 | latent_moe R1, MBS 4, batched Muon | 1 | 18 | 1.8% | ~13k |

| 2026-10-25 | dense R1, MBS 8, fusions + TE CE | 1 | 351 | 35.4% | ~245k |
| 2026-10-25 | moe R1, MBS 8, fusions + TE CE, TE experts | 1 | 102 | 10.3% | ~72k |
| 2026-10-25 | moe R1, MBS 8, fusions + TE CE, torch experts | 1 | 186 | 18.8% | ~131k |
| 2026-10-25 | qwen3moe R1, MBS 8, fusions + TE CE, torch experts | 1 | 185 | 18.7% | ~129k |
| 2026-10-25 | latent_moe R1, MBS 4, fusions + TE CE, torch experts | 1 | 92 | 9.3% | ~66k |

All R1 timings use GBS 32 on one GPU (20 steps, step-20 window). R1 has d=768
and 131k vocab, so the output layer and attention are a large FLOP share; the
22% gate is judged on the node at the rungs we compare (R1-R3).
