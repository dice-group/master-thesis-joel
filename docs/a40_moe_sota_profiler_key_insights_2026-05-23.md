# A40 MoE SOTA Profiler Key Insights - 2026-05-23

This note summarizes the profiler interpretation for the EP=1 A40 MoE
architecture-transfer runs. The full configuration and raw metrics are in
`docs/a40_moe_sota_transfer_profile_results_2026-05-23.md`.

All rows used 3x A40 on one node with `TP=1 PP=1 CP=1 EP=1 DP=3`. This means
all experts were local, so these profiles primarily measure local architecture
efficiency rather than expert-parallel all-to-all behavior.

## High-Level Result

Only the Qwen-style MoE profile is compute-efficient on A40:

| Architecture | Profiled scale | Nsight MFU | Main profiler signal |
| --- | ---: | ---: | --- |
| Qwen3 235B-A22B MoE | 600m_active | 38.25% | GEMM-heavy and near target |
| Kimi MLA MoE | 300m | 5.44% | elementwise/copy/attention dominated |
| DeepSeek MLA+MTP MoE | 300m | 6.13% | elementwise/copy/attention dominated |
| DeepSeek MLA MoE | 300m | 5.00% | elementwise/copy/attention dominated |
| GLM-4.5 Air MoE | 100m | 7.55% | elementwise/copy dominated; 300m OOM |

Communication is not the current bottleneck for the MLA/GLM rows under EP=1.
Their Nsight communication share is below `1%`. The bottleneck is local kernel
fragmentation and memory movement.

## Qwen3 235B-A22B MoE

Profiled row:

```text
qwen235_ep1_profile_mbs3_gbs108_cf075_no_pad
scale=600m_active, MBS=3, GBS=108, top-k=4, experts=12
```

Profiler signals:

| Bucket | Nsight time |
| --- | ---: |
| GEMM / expert dense | 43.221% |
| Elementwise | 18.147% |
| Copy / memory | 17.802% |
| Attention | 8.750% |
| Communication | 5.961% |
| Router / dispatch | 1.600% |

Key insight:

Qwen is the only transferred MoE shape that is GEMM-dominant. That is why it
reaches `38.25%` Nsight-profiled MFU on A40. The model is large enough and its
expert work is chunky enough to amortize routing, copy, and launch overhead.

Implication:

Keep this as the A40 high-MFU reference. Further work should focus on preserving
this GEMM dominance when moving to larger scales or H100. Communication is
non-trivial at about `6%`, but it is not yet the limiting factor at EP=1.

Next checks:

- Compare `EP=1` vs `EP>1` only after local MLA/GLM rows become healthier.
- Use this row as the target kernel mix for the other MoE designs.
- Preserve MBS3/GBS108 unless H100 memory allows a cleaner larger microbatch.

## Kimi MLA MoE

Profiled row:

```text
kimi_300m_ep1_profile_mbs3_gbs108_ceoff_cf075_no_pad
scale=300m, MBS=3, GBS=108, top-k=4, experts=8, CE fusion off
```

Profiler signals:

| Bucket | Nsight time |
| --- | ---: |
| Elementwise | 36.232% |
| Copy / memory | 24.556% |
| GEMM / expert dense | 19.216% |
| Attention | 16.384% |
| Communication | 0.498% |
| Router / dispatch | 0.584% |

Key insight:

Kimi MLA is not communication-limited. It is dominated by elementwise kernels,
copy/memory movement, and attention. GEMM is only about `19%`, far below Qwen's
`43%`, so the GPUs are busy but not doing enough dense matmul work.

Implication:

The current Kimi transfer is not a viable >30% MFU A40 shape. Scaling EP or
adding dispatcher overlap will not fix the primary issue because EP
communication is already negligible in this local-expert profile.

Next checks:

- Investigate MLA attention memory layout and fused attention path.
- Reduce reshape/copy transitions around MLA projections and routing.
- Try a larger active shape only if memory can be reduced first.
- Keep CE fusion off for now because CE-on variants contributed to OOM pressure.

## DeepSeek MLA+MTP MoE

Profiled row:

```text
deepseek_mtp_300m_ep1_profile_mbs3_gbs108_ceoff_cf075_no_pad
scale=300m, MBS=3, GBS=108, top-k=2, experts=8, MTP on, CE fusion off
```

Profiler signals:

| Bucket | Nsight time |
| --- | ---: |
| Elementwise | 37.428% |
| Copy / memory | 23.980% |
| GEMM / expert dense | 19.173% |
| Attention | 15.183% |
| Communication | 0.588% |
| Router / dispatch | 0.363% |

Key insight:

MTP increases counted model FLOPs slightly, so this row has the best MLA-family
MFU at `6.13%`, but the profiler shape is still unhealthy. It remains dominated
by elementwise and memory movement, not GEMM.

Implication:

MTP does not solve the underlying A40 efficiency problem. It changes accounting
and adds work, but the local kernel mix is still fragmented. The memory headroom
is also tight: 300m MBS4 OOMed, while MBS3 used about `34.4 GB` allocated.

Next checks:

- Treat MTP as a model-design axis, not as an MFU fix.
- Profile MTP-specific heads separately if possible to confirm whether they add
  useful GEMM or more elementwise/copy pressure.
- Reduce MLA attention and copy overhead before increasing microbatch.

## DeepSeek MLA MoE

Profiled row:

```text
deepseek_mla_300m_ep1_profile_mbs3_gbs108_ceoff_cf075_no_pad
scale=300m, MBS=3, GBS=108, top-k=2, experts=8, CE fusion off
```

Profiler signals:

| Bucket | Nsight time |
| --- | ---: |
| Elementwise | 36.258% |
| Copy / memory | 24.643% |
| GEMM / expert dense | 18.740% |
| Attention | 16.888% |
| Communication | 0.666% |
| Router / dispatch | 0.408% |

Key insight:

DeepSeek MLA without MTP is the cleanest MLA control, and it shows the same
basic bottleneck as Kimi: not enough GEMM, too much elementwise/copy/attention.
The profile reached only `5.00%` MFU.

Implication:

The DeepSeek-style MLA recipe needs local kernel and memory-layout work before
it is meaningful to tune distributed communication. The 300m MBS4 fit run also
worked, but only reached `5.06%` MFU, so increasing microbatch alone did not
materially improve efficiency.

Next checks:

- Start from the no-MTP variant when debugging MLA efficiency because it is
  simpler and has slightly more memory headroom.
- Inspect attention softmax and projection layouts; 600m CE-off OOMs moved into
  MLA attention/softmax, not CE.
- Add sequence-parallel-compatible norm support before retrying TP2 memory
  relief.

## GLM-4.5 Air MoE

Profiled row:

```text
glm45_100m_ep1_profile_mbs4_gbs144_ceoff_cf075_no_pad
scale=100m, MBS=4, GBS=144, top-k=2, experts=4, MTP-style path, CE fusion off
```

Profiler signals:

| Bucket | Nsight time |
| --- | ---: |
| Elementwise | 39.299% |
| Copy / memory | 23.218% |
| GEMM / expert dense | 19.377% |
| Attention | 12.994% |
| Communication | 0.317% |
| Router / dispatch | 0.319% |

Key insight:

GLM is the most memory-constrained transferred recipe. The 300m rows OOMed even
with CE fusion disabled, so the profiled row had to fall back to 100m. At 100m
it reaches `7.55%` MFU, but the kernel mix is still dominated by elementwise and
copy/memory work.

Implication:

The current GLM transfer is useful as a profiling/debug target, not yet as a
fair MFU comparison against Qwen 600m. Its memory behavior must be fixed before
larger GLM rows can be profiled on A40.

Next checks:

- Reduce GLM/MLA attention activation memory first.
- Try smaller sequence or recompute-policy probes only to isolate memory
  pressure, not as final comparison settings.
- Once 300m fits, rerun the same Nsight/PyTorch profiler stages before judging
  GLM architecture efficiency.

## Cross-Architecture Conclusions

1. `EP=1` worked as intended for isolating local architecture efficiency.
2. Communication is not the MLA/GLM bottleneck in these profiles.
3. Qwen is efficient because GEMM dominates; MLA/GLM are inefficient because
   elementwise and copy/memory dominate.
4. The first optimization target should be local memory traffic and kernel
   fusion, not DeepEP or all-to-all overlap.
5. TP2 is blocked by the current recipe stack: MoE+TP requires sequence
   parallel, but the current LayerNorm path rejects sequence parallel.
6. For the next iteration, make MLA/GLM more GEMM-heavy and memory-efficient,
   then revisit distributed expert parallelism.

Follow-up artifacts:

- Exact top-kernel/operator hotspot export:
  `docs/a40_mla_glm_profile_hotspots_2026-05-23.md`
- Local-efficiency run plan and prepared matrix stages:
  `docs/a40_mla_glm_local_efficiency_next_steps_2026-05-23.md`
