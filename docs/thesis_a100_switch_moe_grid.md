# Thesis A100 Switch MoE Grid

This document maps the master-thesis proposal grid into this repository's
Megatron Bridge throughput harness.

Source of truth:

- `master_thesis/docs/THESIS_EXPERIMENT_DECISION_RECORD_2026-05-24.md`
- `master_thesis/proposal/sections/experimental_setup_appendix.tex`

## Encoded Recipe

Family: `thesis_switch_swiglu`

Fixed Stage 1 recipe:

```text
decoder-only Transformer
seq_length=2048
vocab_size=64000
untied input/output embeddings
RoPE, RMSNorm, SwiGLU
BF16 mixed precision
Switch-style MoE FFN in every block for E>1
topk=1 token-choice routing
G=1, non-fine-grained experts
moe_ffn_hidden_size = 3 * hidden_size
```

`E=1` is implemented as a true dense SwiGLU baseline, not as a
one-expert MoE layer. This avoids router overhead contaminating the dense
scaling-law baseline.

## Encoded Scales

| scale labels | layers | hidden | heads | expert FFN | active params | max token budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `thesis_a_e{1,4,16,32}` | 8 | 512 | 8 | 1536 | 92,807,168 | 8B |
| `thesis_b_e{1,4,16,32}` | 12 | 768 | 12 | 2304 | 190,334,976 | 16B |
| `thesis_c_e{1,4,16,32}` | 16 | 1024 | 16 | 3072 | 349,208,576 | 32B |
| `thesis_d_e{1,4,16,32}` | 20 | 1280 | 20 | 3840 | 589,875,200 | 32B |

Stored parameter counts vary with `E`:

| ladder | E=1 | E=4 | E=16 | E=32 |
| --- | ---: | ---: | ---: | ---: |
| A | 92.807M | 149.430M | 375.923M | 677.913M |
| B | 190.335M | 381.438M | 1.146B | 2.165B |
| C | 349.209M | 802.193M | 2.614B | 5.030B |
| D | 589.875M | 1.475B | 5.014B | 9.732B |

Validate the encoded grid with:

```bash
python pipeline_tools/validate_thesis_scaling_grid.py \
  --csv outputs/thesis_switch_grid.csv \
  --markdown outputs/thesis_switch_grid.md
```

Validate the A100 MFU matrix invariants with:

```bash
python pipeline_tools/report_thesis_a100_core_promotions.py \
  --validate-matrix
```

This preflight checks the dataset-independent optimization rules for the core
grid: `seq_length=2048`, A100 peak denominator, one 4-GPU node, `TP=PP=CP=1`,
the expected dense/MoE variant coverage, dropless MoE defaults, Transformer
Engine BF16/fused-CE settings, grouped GEMM, router/permute fusion, all-to-all
dispatch, communication overlap, delay-wgrad, and
`CUDA_DEVICE_MAX_CONNECTIONS=8`.

## A100 MFU Probe Matrix

Matrix:

```text
configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml
```

The matrix uses the A100 settings promoted during the Qwen MoE optimization:

```text
Transformer Engine BF16
TE fused cross entropy
grouped GEMM
router and permute fusion
RoPE, bias/dropout, persistent norm, masked softmax fusions
alltoall dispatcher
overlap_moe_expert_parallel_comm=true
delay_wgrad_compute=true
CUDA_DEVICE_MAX_CONNECTIONS=8
```

Recommended execution order:

1. `smoke_a_e1_e4`
   - validates dense and MoE recipe construction on 1 and 4 GPUs.
2. `dense_e1_mfu_sweep`
   - sweeps dense MBS for all ladders.
3. `moe_e4_mfu_sweep`
   - tests `EP=1/2/4` and MBS growth for small expert count.
4. `moe_e16_mfu_sweep`
   - tests `EP=2/4`; `EP=1` is intentionally skipped because large ladders
     would replicate too many expert weights.
5. `moe_e32_mfu_sweep`
   - tests `EP=2/4` with conservative MBS values.

Dry-run example:

```bash
/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-noctua2/bin/python \
  pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260524 \
  --stage smoke_a_e1_e4 \
  --max-gpus 4 \
  --dry-run
```

Then submit one stage at a time after inspecting the dry-run configs.

After a stage finishes, aggregate the results and refresh the core promotion
report:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_noctua2_scaling_probe_fixture \
  --matrix configs/scaling/noctua2_a100_thesis_switch_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260524 \
  --stage aggregate

python pipeline_tools/report_thesis_a100_core_promotions.py \
  --results-csv outputs/pipeline_runs/noctua2_a100_thesis_switch_moe_mfu_20260524/analysis/all_probe_results.csv \
  --output-md docs/a100_core_model_optimization_report.md
```

## Promotion Rule

For each `(ladder, E)`, promote exactly one A100 training layout:

```text
TP, PP, CP, EP, ETP, DP/EDP
micro_batch_size
global_batch_size
capacity mode
expected MFU
tokens/sec
max allocated/reserved memory
drop-rate diagnostics for MoE rows
```

For Stage 1 scaling-law runs, prefer dropless routing. If dropless cannot fit,
fall back to `capacity_factor=1.0` with no padding and mandatory dropped-token
logging. Lower capacity factors may be useful MFU diagnostics, but they should
not define the scaling-law loss surface unless real-corpus validation proves
the drop rate is harmless.

## Frozen A100 Core Policy

For Noctua2 A100 scaling-law runs, expert parallelism is not a throughput
optimization at the studied model sizes. Use `EP=1` whenever it fits. Use
`EP>1` only when EP1 cannot fit memory under clean dropless routing.

The preferred memory-recovery path is distributed optimizer plus DP
communication overlap:

```text
ddp.use_distributed_optimizer=true
optimizer.use_distributed_optimizer=true
ddp.overlap_grad_reduce=true
ddp.overlap_param_gather=true
```

The focused A100 pass recovered the key memory-ceiling rows without token
dropping:

| row | canonical clean A100 config | MFU |
| --- | --- | ---: |
| A/E32 | EP1, MBS30, GBS480, distributed optimizer + DP overlap | 30.66% |
| B/E16 | EP1, MBS18, GBS576, distributed optimizer + DP overlap | 35.18% |
| D/E4 | EP1, MBS7, GBS112, distributed optimizer + DP overlap | 39.33% |

Selective recomputation is disabled by default for these A100 thesis rows
because it reduced MFU in the focused pass. EP2+ rows remain feasible, but the
profiled representatives are communication-bound: B/E32 EP2 and C/E16 EP2
spent about 52% of CUDA kernel time in NCCL, and D/E4 EP2 spent about 39.5%.

The last narrow EP2 dispatcher retry did not change this rule. `alltoall` with
MoE overlap and delayed wgrad reached only 17.78% MFU for B/E32 and 14.74% MFU
for C/E16. Flex/DeepEP could not be evaluated on the current Noctua2 build
because DeepEP reports that NVSHMEM was disabled at compilation time.

The later EP2 recovery pass improved the two most actionable systems-limited
rows by increasing local batch size, enabling distributed optimizer plus DP
overlap, keeping router dtype FP32, and sweeping
`CUDA_DEVICE_MAX_CONNECTIONS`. B/E32 now uses `EP2 MBS10 GBS640 CM8` at 25.29%
MFU, and C/E16 now uses `EP2 MBS4 GBS256 CM2` at 26.05% MFU. These are the best
current A100 rows, but they still remain below the 30% compute-clean threshold.
PyTorch profiler rows for these recovered EP2 configs stalled before training;
use Nsight Systems for further attribution.

Nsight Systems traces were captured for the three recovered EP1 winners. They
are attribution evidence only because trace/export overhead lowers the measured
MFU. These traces predate the final clean MBS expansion pass for B/E16 and
D/E4, so the clean rows above remain the source of truth.

| row | Nsight artifact | main CUDA kernel split |
| --- | --- | --- |
| D/E4 EP1 MBS4 | `focused_winner_nsys_profiles/.../d_e4_ep1_mbs4_distopt_nsys_gbs64/nsys/profile.nsys-rep` | GEMM 41.9%, copy/misc 15.7%, NCCL 10.9%, elementwise 10.6%, attention 10.4% |
| B/E16 EP1 MBS16 | `focused_winner_nsys_profiles/.../b_e16_ep1_mbs16_distopt_nsys_gbs512/nsys/profile.nsys-rep` | GEMM 40.6%, copy/misc 17.9%, elementwise 12.6%, attention 11.9%, NCCL 4.3% |
| A/E32 EP1 MBS30 | `focused_winner_nsys_profiles/.../a_e32_ep1_mbs30_distopt_nsys_gbs480/nsys/profile.nsys-rep` | GEMM 35.3%, copy/misc 15.4%, elementwise 14.5%, attention 10.3%, NCCL 8.6% |

Scaling-law interpretation: dense and EP1 MoE rows are compute-clean after
this policy. Rows that require EP2+ are hardware/topology-constrained A100
observations and should be caveated separately from architecture-optimal
scaling-law points.

Final MBS expansion note: D/E4 improves monotonically through MBS7 and OOMs at
MBS8, making MBS7 the practical 40GB edge. B/E16 improves to MBS18 and then
fails at MBS19/20 with memory-ceiling NCCL CUDA errors. A/E32 does not improve
past MBS30; MBS33 is a near tie at 30.61% MFU with higher memory pressure, and
MBS34 OOMs.

## Full Proposal Templates

The matrix includes `proposal_ladder_*_full_budget_template` stages for the
maximum token budgets. They are templates, not the first jobs to submit. Exact
checkpoint/eval intervals must be derived from the promoted global batch size
so checkpoints land on the proposal token points:

```text
A: 0.5B, 1B, 2B, 4B, 8B
B: 0.5B, 1B, 2B, 4B, 8B, 16B
C/D: 0.5B, 1B, 2B, 4B, 8B, 16B, 32B
```

For the one-day Noctua2 POC, the locked launch subset is documented in
`docs/a100_poc_scaling_run_plan_2026-05-25.md`. It uses A/B only, expert
counts E1/E4/E16, and K={1,16,50,200}, for 24 total runs and 288B total planned
training tokens. The corresponding matrix stage is
`poc_ab_e1_e4_e16_full_budget`.
