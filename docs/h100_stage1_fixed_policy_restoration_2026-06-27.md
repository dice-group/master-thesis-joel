# H100 Stage 1 Fixed-Policy Restoration

Date: 2026-06-27

This workflow restores production-candidate H100 configs after the Stage 1
batch-policy decision. It measures the plateau condition `GBS=128` only.

Targets:

- Dense `E=1`: `>=40%` proposal MFU.
- MoE `E={4,16,32}`: `>=30%` proposal MFU.
- Routing stays near-dropless: no capacity factor, no pad-to-capacity, no
  token-dropping throughput wins.

The old high-MFU table remains systems-reference evidence. Rows here are the
production candidates because they keep the fixed Stage 1 global-batch policy.

## Run Order

Use a fresh `OUT` path for a new attempt:

```bash
OUT=outputs/pipeline_runs/h100_stage1_fixed_policy_restoration_20260627 \
  bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh preflight
```

Then run phases gradually:

```bash
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh submit-dense-ab
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh collect-dense-ab

bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh submit-local-ab
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh collect-local-ab

bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh submit-local-ab-memory
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh collect-local-ab-memory

bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh submit-local-ab-precision
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh collect-local-ab-precision

bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh submit-dense-cd
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh collect-dense-cd

bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh submit-local-cd
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh collect-local-cd

bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh submit-ep
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh collect-ep
```

Run profiler phases only after the corresponding clean row is stable:

```bash
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh submit-local-nsys
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh collect-local-nsys

bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh submit-ep-nsys
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh collect-ep-nsys
```

Build the summary:

```bash
bash scripts/launch_h100_stage1_fixed_policy_restoration_20260627.sh report
```

Main report:

```text
outputs/pipeline_runs/h100_stage1_fixed_policy_restoration_20260627/analysis/h100_stage1_fixed_policy_restoration_report.md
```

## Evidence Rules

- Clean non-profiled rows are the only promotion source for MFU.
- Nsight rows are diagnostic only.
- Each promoted row needs stable post-warmup throughput, finite loss,
  step-time CV below about `5%`, no OOM, and no token-drop pathology.
- If two safe ablations on the same row improve MFU by less than `3%`, stop
  that row and document the blocker before spending more H100 time.

## Current First Candidates

The matrix starts from fixed-GBS legal shapes closest to the prior high-MFU
locks:

- Dense A/B: replay and memory-edge MBS candidates at `GBS=128`.
- Local MoE A/B: TE op fuser, attention CUDA graph, allgather EP1, larger legal
  microbatches.
- Local MoE A/B memory edge: targeted A/E16, A/E32, and B/E32 rows for cases
  where Nsight shows GEMM-dominated steps rather than routing/permute overhead.
- Local MoE A/B precision replay: fixed-GBS replay of the old
  precision-aware/distributed-optimizer knob for under-target A/E16, A/E32,
  and B/E32 local MoE rows.
- Local MoE C/D: E4/E16 EP1 rows that do not require all-to-all.
- EP rows: C/E32 EP2, D/E16 EP2, and D/E32 EP4 at fixed `GBS=128`.

Do not compare these directly to the old row-specific-GBS locks without
labeling that difference. The purpose of this workflow is production-policy
restoration, not unconstrained systems-best MFU.

## 2026-06-27 Evidence

Current report:

```text
outputs/pipeline_runs/h100_stage1_fixed_policy_restoration_20260627/analysis/h100_stage1_fixed_policy_restoration_report.md
```

Clean A/B fixed-policy rows completed:

| row | status | proposal MFU | tok/s/GPU | CV | reserved GB | decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| A dense MBS64 | ok | 37.23% | 661,562 | 0.708% | 59.844 | hold |
| B dense MBS64 | ok | 39.65% | 343,593 | 0.051% | 92.161 | hold, memory edge |
| A E4 MBS64 | ok | 32.29% | 573,870 | 0.559% | 55.346 | pass |
| A E16 MBS64 | ok | 26.28% | 467,113 | 6.951% | 58.049 | hold |
| A E32 MBS64 | ok | 24.14% | 429,006 | 6.127% | 61.698 | hold |
| B E4 MBS64 | ok | 33.83% | 293,144 | 0.425% | 82.364 | pass |
| B E16 MBS64 | ok | 33.69% | 291,969 | 0.496% | 91.350 | pass, memory edge |
| B E32 MBS32 | ok | 27.81% | 240,941 | 3.218% | 76.282 | hold |

Profiler rows showed TE/GEMM-dominated local MoE steps, not router or
permutation dominance:

| row | profiler MFU | top phase | top phase share | decision |
| --- | ---: | --- | ---: | --- |
| A E16 MBS64 | 19.87% | `te_gemm` | 41.99% | diagnostic only |
| A E32 MBS64 | 16.08% | `te_gemm` | 42.30% | diagnostic only |
| B E32 MBS32 | 27.10% | `te_gemm` | 47.39% | diagnostic only |

Rejected branches:

- MBS-only memory edge:
  - A E16/E32 MBS128 OOMed in the final vocab projection.
  - B E32 MBS64 with `core_attn` or `moe_act` selective recompute still OOMed
    in the final vocab projection.
  - The OOM allocations were `31.25 GiB` for A MBS128 and `15.62 GiB` for
    B MBS64, so recompute does not address the primary memory wall.
- Precision-aware/distributed optimizer replay:
  - A E16 improved only from `26.28%` to `26.85%`.
  - A E32 improved only from `24.14%` to `24.34%`.
  - B E32 fell from `27.81%` to `27.44%`.
  - This branch is rejected for promotion under the `>=3%` improvement rule.

Current interpretation:

- Local A/B E16/E32 fixed-policy rows are constrained by legal microbatch
  shapes and the `64k` vocab projection memory wall.
- Simple optimizer-memory replay and selective recompute are not enough.
- The next justified branch should directly address output projection/logit
  memory or numerical format uniformly, for example a narrowly scoped TP2
  vocab-sharding test or a recipe-wide FP8 validation gate. Do not run either
  as a production promotion until clean throughput and loss/routing equivalence
  are checked.

Independent review agreed with stopping this branch. The recommended next step
is a no-H100 feasibility gate for exactly one TP2 vocab-sharding candidate:
`thesis_b`, `E32`, `GBS=128`, `MBS=64`, `TP=2`, `EP=1`, allgather, with no
token dropping, pad-to-capacity, top-k, tokenizer, data, or sequence-length
change. Submit one clean H100 row only if that dry-run/config gate passes.
