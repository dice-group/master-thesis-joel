# Qwen3 L33 MoE expert-informed experiment plan

**Status:** P0 measured on 2026-08-15; this document still does not authorize
production training.
**Evidence base:** Four reviews of the uploaded Qwen3 optimization package.
**Goal:** Test whether the current one-node systems result can move toward 20%
logical 6N MFU without changing model semantics.

## Frozen comparison contract

Keep these identical between every control and candidate in this systems
family:

| Dimension | Frozen value |
| --- | --- |
| Architecture | Qwen3-derived L33, 128 routed experts, Top-8, no shared experts |
| Routing | Dropless/no token dropping; no capacity or padding changes |
| Precision | BF16 compute; existing FP32 master parameters and optimizer moments |
| Parallelism | One-node baseline TP1/PP1/CP1/EP4/ETP1/DP1 unless the experiment explicitly tests topology |
| Batch | Sequence length 4096, GBS64, MBS2; preserve token accounting |
| Runtime | Existing pinned Bridge/Megatron/DeepEP/NCCL/TE stack; no package installation |
| Data family | Mock-data systems results; native tokenizer/K200 is a separate confirmation family |
| Measurement | Unprofiled 160-step window, accepted iterations 100--160 |

Remove the explicit telemetry-off override from both fresh control and
candidate. The candidate must carry its own direct routing/drop records.

## Gate 0: inventory before GPU experiments

Run read-only measurements on the exact allocated node and record them with the
control receipt:

```bash
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,pstate,\
clocks.current.sm,clocks.max.sm,clocks.current.memory,power.draw,power.limit,\
temperature.gpu --format=csv
nvidia-smi -q -d PERFORMANCE,CLOCK,POWER,MEMORY,ECC
nvidia-smi topo -m
nvidia-smi nvlink -s
numactl -H
lspci -tv
ibdev2netdev
ibv_devinfo
```

Also capture, from every rank after Megatron initialization:

```text
global/local rank, hostname, GPU UUID
TP, PP, CP, dense-DP, EP, ETP, EDP group sizes and memberships
num_microbatches and tokens per optimizer update
loaded PyTorch/CUDA/TE/DeepEP/NCCL versions and library paths
repository, Bridge, Megatron, profile, and shared-library hashes
```

Do not decide SXM versus NVL, four-way versus pairwise NVLink, or EP/DP
semantics from a profile label or memory headroom alone.

### Live Gate-0 result on holder `2438755`

The live read-only receipt is now recorded in
[`qwen3_moe_gate0_receipt_2026-08-15.md`](qwen3_moe_gate0_receipt_2026-08-15.md).
Both allocated nodes are H100 SXM5 94GB and every local pair reports `NV6`.
Therefore the `4 -> 2` domain-width experiment is rejected for this holder;
retain `NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=4` and start with P0 plain EP
overlap after the fresh direct-telemetry control.

## Ranked experiment matrix

The ranges below are engineering estimates from the reviews, not measured
results. They overlap and must not be multiplied.

| Priority | Experiment | One effective change | Expected effect | Condition |
| --- | --- | --- | --- | --- |
| P0 | Plain EP overlap | `overlap_moe_expert_parallel_comm=false` → `true` | Approximately 4--15% step reduction; central expectation 6--10% | Highest-value unconditional candidate after fresh control |
| P0-T | DeepEP domain width | `NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=4` → `2` | Approximately 3--12% if topology is actually pairwise | Only if node-level topology proves two-GPU domains; keep EP4 |
| P0-D | All-rank diagnostic | Profile ranks `[0,1,2,3]` instead of rank 0 only | No throughput claim | Distinguish topology/routing/host-rank asymmetry; diagnostic only |
| P1 | EP2/EDP2 topology branch | EP4 → EP2 and EDP1 → EDP2 | Approximately 5--12% only if pairwise NVLink and memory/gradient gates pass | Separate experiment; do not combine with domain-width test |
| P1 | Attention-only TE graphs | `cuda_graph_impl=none` → `transformer_engine`, scope `attn` | Approximately 0--9%; likely 2--4% | After overlap/topology; prove capture and replay |
| P1/P2 | DeepEP analytical SMS/default | Remove SMS24 override | Approximately 0--4% | Only if the local build proves analytical selection is active |
| P2 | Manual synchronized GC | `manual_gc=false, interval=0` → `true, interval=5` | Usually 0--2%; likely variance reduction | Only if all-rank tracing shows host-side pauses |
| P2 | Delayed expert WGRAD | `delay_wgrad_compute=false` → `true` | Approximately 0--2.5% incremental | Only after plain overlap wins; graphs remain off initially |
| P2 | Existing HybridEP comparison | DeepEP backend → HybridEP | Approximately 3--12% if already installed | Read-only import/source gate; never install packages |

### P0-T: topology correction, first branch

If hardware proves that the four GPUs are not one four-rank NVLink/NVSwitch
domain, compare:

```diff
- NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=4
+ NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=2
```

Keep EP4, SMS24, telemetry, batch, precision, and GPU ordering fixed. Require
the effective runtime dump to show the new domain membership. Reject before a
throughput run if the physical topology is four-way or the variable is not
consumed by the pinned dispatcher.

The EP2/EDP2 proposal is a separate branch, not an automatic follow-up:

```diff
- expert_model_parallel_size=4
+ expert_model_parallel_size=2
```

Only consider it after confirming the expected physical pairing, resident
expert-memory headroom, EDP gradient correctness, and actual runtime group
semantics. It changes the parallel layout and must not be presented as the
same test as domain-width correction.

### P0: plain EP communication overlap

Use this as the first unconditional performance candidate if topology does not
justify P0-T, or as the next candidate after a topology result:

```diff
- model.overlap_moe_expert_parallel_comm=false
+ model.overlap_moe_expert_parallel_comm=true
  model.delay_wgrad_compute=false
  model.moe_shared_expert_overlap=false
  model.cuda_graph_impl=none
```

The startup log must prove that the pinned Bridge/Megatron path consumed the
flag and did not silently fall back. A prior ordinary gradient-overlap failure
does not prove that EP overlap will fail, but it requires strict gradient and
deadlock gates.

### Measured P0 result: 8-GPU EP4/DP2 plain EP overlap

On holder `2438755` (`gpu1013,gpu1018`), with the frozen BF16/GBS64/MBS2/
sequence-4096/Top-8/no-drop/SM20/LOC contract, two fresh matched pairs were
valid:

| Pair | Control tok/s | Overlap tok/s | Paired gain |
| --- | ---: | ---: | ---: |
| A | 124,050.73 | 137,796.47 | +11.081% |
| B | 135,349.03 | 140,688.03 | +3.945% |

Every run completed 160 steps with direct zero-drop telemetry, finite loss and
gradients, zero skips/NaNs, NCCL 2.30.7, and a stable plateau (at most 2.031%
spread). The candidate mean is 139,242.25 tok/s / 12.038% logical MFU, +7.357%
over the mean matched control. Candidate cross-pair spread is 2.098%; controls
drifted between pairs, so only the paired gains are used for promotion.

**Decision:** P0 is the production-candidate systems setting: retain EP4/DP2,
SM20, domain width 4, LOC DP2, and
`overlap_moe_expert_parallel_comm=true`. It still requires paired 512-step,
native-data/checkpoint-resume, and explicit production-launch gates.

### P1: attention-only CUDA graphs

Test only after an overlap/topology incumbent is confirmed:

```diff
- model.cuda_graph_impl=none
+ model.cuda_graph_impl=transformer_engine
+ model.cuda_graph_scope=["attn"]
+ model.cuda_graph_warmup_steps=3
+ model.use_te_rng_tracker=true
+ rng.te_rng_tracker=true
```

Keep `NCCL_GRAPH_REGISTER=0` and expandable allocation settings as required by
the pinned runtime. Do not graph dynamic DeepEP dispatch or the full iteration.
The graph must show successful capture and replay; a configured flag is not
evidence that a graph was used.

## Common startup, health, and promotion gates

Every candidate must pass these gates before it can be compared:

- 16-step startup within the existing timeout;
- effective configuration and process groups printed from runtime;
- finite loss and gradients, no `None` gradients;
- direct candidate-side zero-drop records and exact assignment counts;
- zero skips and NaNs;
- required fused grouped-GEMM/router/permutation guards present;
- at least 8 GiB memory headroom;
- same loaded NCCL/DeepEP/TE libraries, GPU UUIDs, clocks, power state, and
  CPU/NUMA binding as the control;
- no profiler, graph-capture, initialization, or JIT work in the accepted
  throughput window.

Use an interleaved sequence such as:

```text
fresh control -> candidate A -> fresh/bracketing control -> candidate B
```

Each throughput phase uses 160 steps and accepts iterations 100--160 with
plateau spread at most 3%. Promote only if both candidate repeats clear the
2% matched-control gate. For a small 2--3% claim, add a third paired block or
bootstrap the paired step-time difference.

After promotion, run a sustained unprofiled confirmation of at least 512
steps. Only then capture Nsight for the exact winner. Nsight validates the
mechanism—more overlap, less exposed combine/dispatch, fewer synchronization
gaps—but never replaces unprofiled throughput evidence.

## Diagnostics required to choose between hypotheses

Collect per layer and rank, without changing routing semantics:

- routed assignments and tokens per local expert;
- max/mean/CV and hot/empty expert counts;
- send/receive and dispatch/combine bytes;
- dropped assignments and zero-retained tokens;
- DeepEP scale-up groups and actual communication-SM count;
- global rank, local rank, PID, GPU UUID, CPU list, and NUMA node.

For rank asymmetry, compare rank-0 ownership with all-rank ownership and rotate
GPU order in a diagnostic run. If the outlier follows the profiler owner it is
instrumentation; if it follows logical rank it is orchestration; if it follows
a physical GPU, investigate topology, clocks, and NUMA affinity.

## Scale-out decision: EP4/DP2 versus EP8/DP1

Keep EP8/DP1 blocked. The actual DeepEP cross-node dispatch path failed; a
narrow NCCL probe is not a model-training authorization.

Prefer EP4/DP2 for aggregate scale-out because it keeps expert all-to-all
inside each four-GPU node and limits cross-node traffic primarily to data/
expert-replica collectives. Before a full-model phase, reconcile and hash the
raw topology and DP collective receipts, verify both expert-DP and dense-DP
groups, and run a bounded full-model startup.

EP4/DP2 does not increase MFU by itself. Ideal linear scaling of the current
one-node result is 153,157.280 tok/s on eight GPUs with the same per-GPU MFU.
Report scaling efficiency and aggregate throughput separately.

## What must not be done

- Do not change Top-8, no-drop semantics, architecture, precision, GBS, or
  scientific data semantics in a systems A/B arm.
- Do not stack topology, overlap, graphs, SMS, telemetry, and backend changes
  into one candidate.
- Do not use Nsight timing, startup tokens/s, health tokens/s, or profiler
  windows as throughput evidence.
- Do not run the current SMS24 B phase until a fresh direct-telemetry control
  establishes a qualifying isolated gain.
- Do not treat a no-model EP4/DP2 pass as full-model throughput evidence.
- Do not pursue EP8/DP1 model training.
- Do not install packages, patch upstream Megatron-LM, create nested Slurm
  jobs, or launch production training from this plan.

## Exit criteria for the 20% goal

Keep 20% as a live target only if a matched, telemetry-on candidate produces a
large and repeatable step-time reduction, and the confirmed hardware denominator
is compatible with the target. If overlap and topology tests remain below the
2% promotion gate or the combined confirmed result stays near 90--95k tok/s,
report approximately 16--18% SXM MFU (or high-18% NVL MFU) as the defensible
ceiling for this frozen BF16 runtime.
