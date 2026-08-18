# Qwen3 L33 MoE expert-review synthesis

**Date:** 2026-08-15
**Scope:** Four independent reviews of the ten-file Qwen3 optimization package.
**Purpose:** Record the shared conclusions, material disagreements, and the
decision-relevant next steps. This is a systems-optimization review, not
production authorization.

## Executive conclusion

The experts do not recommend four unrelated strategies. They converge on one
diagnosis and a short sequence of tests:

1. verify the actual GPU SKU, fabric topology, runtime process groups, and
   loaded libraries;
2. establish a fresh telemetry-on SMS24 control;
3. test plain expert-parallel communication overlap as the highest-value
   unconditional candidate;
4. test a topology-aligned DeepEP configuration if hardware evidence requires
   it;
5. only then investigate attention-only CUDA graphs, host synchronization,
   delayed expert WGRAD, SMS selection, or an already-installed HybridEP path.

The reviews agree that 20% logical 6N MFU is not currently demonstrated. Its
credibility depends strongly on the unresolved H100 denominator:

| Assumption | Current logical 6N MFU | Four-GPU 20% target | Gain required |
| --- | ---: | ---: | ---: |
| H100 SXM, 989.5 dense BF16 TFLOP/s | 13.2407% | 115,671.692 tok/s | +51.05% |
| H100 NVL, 835.5 dense BF16 TFLOP/s | 15.6812% | 97,669.226 tok/s | +27.54% |

The package does not contain a definitive node-level `nvidia-smi` identity
receipt. Do not change the MFU denominator or claim that the GPUs are NVL
based only on memory headroom. Under the SXM interpretation, the experts view
20% as not credible in the near term. Under the NVL interpretation, it is a
credible stretch target, not a forecast.

## Shared evidence assessment

| Item | Consensus conclusion |
| --- | --- |
| Best one-node result | 76,578.640 aggregate tok/s, 3,423.2 ms median step, 13.240688% logical 6N MFU under the 989.5 denominator. |
| Result status | Valid systems-throughput A measurement, but not a promoted winner: no B confirmation and no direct candidate-side routing/drop records. |
| Historical result | 74,552.151 tok/s and 12.8903% logical 6N MFU remains valid historical evidence. |
| SMS attribution | SMS24 is only +0.6967% over the matched telemetry-off SMS20 result; the +1.8973% headline bundles telemetry removal and SMS change. |
| Nsight status | Current and historical Nsight reports are bottleneck diagnostics only; their short-window timing and tokens/s are not throughput evidence. |
| Main bottleneck | DeepEP combine first, dispatch second, with exposed communication and persistent rank asymmetry. |
| Overlap | Only about 21--23 ms of communication/compute overlap appears in roughly 19.5 s captures; the current recipe disables EP communication overlap. |
| Rank pattern | Rank 0 is mostly an early waiter; ranks 1--3 carry more exposed combine/dispatch work. This does not identify whether the cause is topology, routing load, or scheduling. |
| Scale-out | EP8/DP1 cross-node DeepEP remains blocked. EP4/DP2 is the preferred scale-out direction, but it is not an MFU shortcut. |
| Scientific scope | Current results are mock-data systems measurements using a Qwen3-0.6B tokenizer path, not native Qwen3-30B-A3B/K200 scientific evidence. |

## Arithmetic corrections

The active-parameter ledger is:

```text
active parameters       = 1,140,584,448
logical 6N FLOPs/token   = 6,843,506,688
tokens/update            = GBS64 × sequence length 4096 = 262,144
262,144 / 3.4232 seconds = 76,578.640 tok/s
```

At 989.5 TFLOP/s per GPU, the correct 20% references are 115,671.692 tok/s
on four GPUs and 231,343.385 tok/s on eight GPUs. The package headline values
115,829.738 and 231,659.475 are stale or use a different denominator.

The reported 147.8 TFLOP/s/GPU is consistent with the larger Megatron model
FLOP ledger, not with logical 6N. Reports must label the FLOP numerator instead
of mixing these metrics.

## Nsight diagnosis

The two profiles reproduce the same structural pattern:

| Profile | Compute | Exposed communication | Idle | Largest class |
| --- | ---: | ---: | ---: | --- |
| Current SMS20 | 45.215% | 31.240% | 23.545% | DeepEP combine |
| Historical DeepEP | 44.945% | 31.993% | 23.062% | DeepEP combine |

Current aggregate diagnostic attribution is approximately 17.637 s combine,
5.589 s dispatch, and 1.115 s all-reduce over the capture. These are summed
profiler attributions, not step times. The evidence supports an exposed
dispatch/combine wall, but not one unique root cause.

The missing discriminators are:

- exact GPU SKU and `nvidia-smi topo -m` output;
- actual DeepEP domain/group membership;
- per-layer/per-rank routed-token and byte counts;
- actual communication-SM policy;
- all-rank CPU/NUMA/process affinity;
- exact loaded DeepEP, NCCL, Transformer Engine, CUDA, and PyTorch libraries.

## Material disagreements between the experts

### 1. H100 SXM versus H100 NVL

Experts 1, 2, and 4 infer H100 NVL from approximately 93.584 GiB usable
memory and argue that 20% is much closer. Expert 3 cites cluster-level
hardware information describing 94-GiB H100 SXM5 nodes and retains the
989.5-TFLOP/s denominator. The supplied package alone cannot settle this.

**Decision:** capture exact product name, UUID, memory, clocks, and topology on
the allocated node before changing MFU accounting.

### 2. Domain-width correction versus EP2/EDP2

Experts 1 and 2 recommend first changing only
`NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN` from 4 to 2 if a two-GPU NVLink
domain is proven. Expert 4 proposes a stronger topology-aligned branch that
also changes EP4 to EP2/EDP2. Expert 3 gives plain EP overlap the highest
unconditional priority.

**Decision:** do not combine these hypotheses. First isolate domain width while
keeping EP4. Consider EP2/EDP2 only as a separate, later experiment after
runtime group semantics, memory headroom, and expert-gradient communication
are proven.

### 3. Optional optimizations

The reviews differ in how aggressively they rank CUDA graphs, manual GC,
DeepEP analytical SMS selection, delayed WGRAD, and HybridEP. They agree that
all are conditional and must follow the first topology/overlap tests. None is
justified as a stacked first candidate.

## Consensus decision

The next work should be a gated systems campaign, not a broad sweep:

- freeze architecture, Top-8, no-drop routing, BF16, sequence length, GBS64,
  MBS2, mock-data result family, and optimizer semantics;
- use direct telemetry in both control and candidate;
- change one effective systems variable at a time;
- require a fresh matched control, 160-step unprofiled windows, B confirmation,
  and then a sustained confirmation before profiling;
- keep EP4/DP2 as the scale-out direction and EP8/DP1 blocked;
- keep all claims explicitly separate as observed, diagnostic, configured,
  receipt-unverified, failed, or non-comparable.

The detailed experiment order and gates are in
[`qwen3_moe_expert_experiment_plan_2026-08-15.md`](qwen3_moe_expert_experiment_plan_2026-08-15.md).

## Current ceiling and target interpretation

The combined gains proposed by the experts are not additive because topology
correction, overlap, and graph/host optimizations attack overlapping portions
of the same communication wall. A reasonable planning envelope is roughly
90--105k tok/s before new measurements:

- about 16--18% logical 6N MFU under the SXM denominator;
- about 18--20% under the NVL denominator.

20% should therefore remain a stretch objective. A weak overlap result makes
approximately 18% the defensible ceiling for the current frozen BF16 setup;
a substantial topology correction plus overlap recovery is required to keep
20% alive.

## Review-scope caveat

The experts reviewed the uploaded ten-file package. Their statements that raw
EP4/DP2 receipts or base profiles were missing mean “missing from that upload.”
Before acting, reconcile those statements against the current repository
handoff and any later receipts. A profile assertion is still not a substitute
for the underlying hashed receipt, and a no-model pass is not full-model
throughput authorization.
