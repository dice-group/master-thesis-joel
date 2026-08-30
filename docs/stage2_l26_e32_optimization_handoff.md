# L26/E32 MoE optimization handoff

## Current decision

There are two sealed results, with deliberately different claim scopes:

| Result | Throughput | Logical MFU | Status |
|---|---:|---:|---|
| GBS128 production-contract baseline | 204,920.0704 tok/s | 17.84449% | Long, stable real-K200 authority |
| GBS1024 HybridEP systems ceiling | 250,992.1069 tok/s | 21.85646% | Valid short systems result; not production-authorized |

The second result is 22.4829% faster, but it changes global batch size,
optimizer-update frequency, dispatcher/runtime, and observability. It must not
silently replace the GBS128 production contract.

The production-contract baseline uses BF16 with ordinary FP32 Adam state,
GBS128, MBS8, TP1/PP4/CP1/EP2/ETP1, dense-DP2/expert-DP1, the
`Et*6|t*7|t*7|t*6L` layout, standard all-to-all dispatch, Transformer Engine
operation fusion, and selective `core_attn` recomputation.

This is an accepted **unprofiled 768-step** late window (iterations 648--768),
not a production authorization. It has 0.635% late-window spread, 9.977 GiB
headroom, finite loss/gradients, and zero skips, NaNs, or token drops.

## Configuration map

The committed-style bundle is `configs/stage2/l26_e32/`:

- `architecture_stage1_l26_e32_v1.json`: frozen scaling-law model contract.
- `runtime_otus_h100_v1.json`: two-node H100 runtime and launcher guardrails.
- `optimization_base_v1.json`: campaign provenance, acceptance policy, and
  preserved decisions.
- `winner_pp4_ep2_mbs8_v1.json`: exact accepted system configuration, metrics,
  receipt hashes, and non-promotion boundary.
- `systems_hybridep_gbs1024_candidate_v1.json`: minimal holder-independent
  declaration of the fastest short systems configuration, including exact
  topology, runtime versions and hashes, environment, Bridge overrides,
  reproduction protocol, and production-adoption gates.
- `results_otus_h100_20260830_v1.json`: machine-readable production result,
  systems ceiling, mechanism ladder, rejected settings, integrity hashes, and
  evidence boundaries.
- `production_merlin_phase2_v1.json`: fail-closed handoff to the materialized
  K200 production plan; it does not submit a job.

The complete historical controller campaign remains at
`configs/scaling/otus_l26_e32_iterative_mfu_v2.json` because the controller
regression suite exercises its phase and launcher contracts. The compact Stage
2 bundle is the reviewed result authority. Superseded narrative and sealed-copy
records are archived under Git history and are intentionally absent from the
working tree.

## What produced the production-contract result

- The measured PP4/EP2 layout replaced the historical PP1/EP8 control while
  preserving the model, optimizer, tokenizer, K200 mixture, and GBS128.
- MBS8, the balanced pipeline layout, TE operation fusion, standard all-to-all,
  and selective attention recomputation were retained because the 768-step
  unprofiled run met the complete health and plateau gates.
- The result is a systems configuration, not a scientific-model amendment.

## How the systems ceiling was reached

The fastest short configuration retained the model, K200 data, BF16 precision,
MBS8, PP4/EP2 topology, TE operation fuser, and selective attention
recomputation. It used GBS1024/GA64, HybridEP SM16, disabled the legacy batch
P2P device synchronization, and removed per-step token-drop telemetry only
after a zero-drop source-dropless reference.

The measured ladder was:

1. On the same host-staged transport, HybridEP SM16 plus guarded
   `batch_p2p_sync=false` improved the GBS512 all-to-all control from
   214,137.1318 to 234,258.4587 tok/s: **+9.3965%**.
2. Retaining MBS8 and increasing GBS512 to GBS1024 increased accumulation from
   32 to 64 microbatches and reached 245,262.2900 tok/s: **+4.6973%**. Profiling
   showed useful compute rising from 49.82% to 52.44% and exposed communication
   falling from 45.17% to 41.96%.
3. The unchanged configuration was reconfirmed on a healthy default-GDR node
   pair at 245,545.1480 tok/s with 0.6375% plateau spread.
4. Removing per-step token-drop telemetry reached 250,992.1069 tok/s:
   **+2.2183%** over the healthy-GDR telemetry-on reference. This is an
   observability result, not a change to capacity or routing semantics.

The retained 50-update receipt used 18 warmups and 32 accepted updates. It had
8,355.45 ms median and 8,427.413 ms mean update time, 3.443% CV, 1.3875%
two-window spread, 14.568 GiB headroom, finite loss/gradients, zero skipped or
NaN updates, eight matching NCCL 2.28.9 receipts, and all required runtime and
fusion guards.

## Negative results and evidence boundaries

- `model.batch_p2p_sync=false` reached a single 18.0877% MFU observation but
  improved only 1.36%; it failed the predeclared 2% promotion threshold.
- Attention-only CUDA-graph capture was healthy, but its 24-step startup and
  capture window is diagnostic-only, not a throughput or MFU promotion.
- GBS2048 regressed 2.3217% from the systems ceiling. MBS16 OOMed; MBS12 was
  capacity-fragile. HybridEP SM32 gained only 0.8606%; HybridEP permute
  relocation gained 0.3632%; both failed the 2% threshold.
- PP2/EP4 with fused MoE-activation recomputation was 29.7272% slower than the
  matched PP4/EP2 control. NVTE extension margins 8/24 were rejected. The fused
  local-loss `isfinite` wrapper was 0.6988% slower than its immediate control.
- The 96-update extension was healthy at 249,032.4419 tok/s / 21.68581% MFU,
  but its four-window spread was 3.4603% against a 3% gate. The superficially
  faster 251,037.1740 tok/s confirm43 was also invalid with 5.8205% spread.
- Do not use profiled, startup, LOC-only, invalid-plateau, altered-GBS, or
  altered-schedule observations as production evidence.

## Lessons and guardrails

- Preserve Slurm's binary directory in `PATH` when using `--export=NIL`; the
  absence of `srun` is a launcher-environment failure, not a model failure.
- Use late unprofiled windows for throughput/MFU decisions. Require finite loss
  and gradients, zero skipped/NaN/drop counters, enough memory headroom, and
  repeated confirmation within 3%.
- Treat a gain below 2% as non-promoted even if its single observation is the
  numerical maximum.
- Keep topology, MBS, dispatcher, overlap, fusion, recomputation, and runtime
  changes separate from architecture, routing, optimizer, data, schedule, and
  evaluation semantics.

## Production handoff

The law-aligned K200 endpoint is 68,682,776,576 executable tokens. Scientific
readouts are at 25%, 50%, 75%, and final; the exact physical 500-H100-hour
checkpoint remains deliberately unresolved until GBS32/64/128 ramp and
checkpoint-cycle measurements are recorded.

At the observed rates, the full horizon corresponds to an idealized 744.819
H100 GPU-hours for the GBS128 production baseline versus 608.100 GPU-hours for
the GBS1024 systems ceiling. The apparent 136.719 GPU-hour saving is planning
math, not a production forecast.

Before adopting the systems ceiling, select and validate the GBS1024 learning
rate and schedule, preserve the tokenizer/K200/token/evaluation/checkpoint
contracts, restore low-frequency device-side zero-drop telemetry, and complete
repeated long unprofiled real-data confirmations on healthy-GDR nodes.

Before launch, require the two GBS128 confirmations, ramp and checkpoint/resume
receipts, fresh K200/tokenizer hashes, materialized-profile dry runs, and
explicit approval. The reservation plan intentionally does not pre-submit the
long trunk or cooldown before those gates freeze the 500-hour readout.

## Preserved evidence

- Accepted receipt:
  `outputs/pipeline_runs/h100_stage2_baseline_allocation_2349063_v1/iterative_mfu_v2/stage3_to_stage2_layout_control768/metrics.json`.
- Effective-phase SHA-256:
  `e3667027bf3b434c1ecd6547265a216b5cfc959ee182d35e4b079bf78c069964`.
- Metrics SHA-256:
  `a14cdbf6b1bf78b7640416ffbb6ac4f693d6db42f5ab958e5cffbd82583adc08`.
- Fastest systems phase:
  `gdr_hybridep_sm16_p2poff_gbs1024_metrics_off_repeat50_k200`.
- Fastest systems effective-phase SHA-256:
  `58a27bc38fe699cf0cd2dc8ad715592ffac4e7d4fde800bcf3fed9dc8d01ae7e`.
- Fastest systems metrics SHA-256:
  `c18c1672c189f888c5804383b61f448b65df978f3a3aa69a877f0800f140c9bf`.
- Fastest systems step-receipt SHA-256:
  `d5958623700d5ca21aae6f831157ea83a923732ba5e172004ef3378e330bcf5d`.
- Archived detailed ledger: Git ref `recovery/pre-reset-untracked-20260811`.
- Archived sealed source record: commit
  `550f2a0c5ffb0cecdacfd1675cd07b2d74910c1d`.
- Bridge commit: `f79fe71e2093e65db3917d9e2ebed66456d4a3f2`.
- Megatron-LM commit: `d0b3b775498a8ae6870075f1a5fc32bc260aa1b3`.

## Proposed review and commit scope

The KISS commit candidate is exactly:

- `configs/stage2/l26_e32/k200_runtime_manifest_otus_2673025_v1.json`
- `configs/stage2/l26_e32/optimization_base_v1.json`
- `configs/stage2/l26_e32/systems_hybridep_gbs1024_candidate_v1.json`
- `configs/stage2/l26_e32/results_otus_h100_20260830_v1.json`
- `docs/stage2_l26_e32_optimization_handoff.md`

Do not include generated `outputs/`, holder/job-specific campaign profiles,
profiler traces, rejected experimental runtime patches, campaign-controller
changes, or their tests in this focused result/configuration commit. Those
working-tree artifacts remain available for forensic review but are not needed
to express or reproduce the selected native systems configuration.

Review the proposed files without staging or committing:

```bash
jq empty \
  configs/stage2/l26_e32/k200_runtime_manifest_otus_2673025_v1.json \
  configs/stage2/l26_e32/optimization_base_v1.json \
  configs/stage2/l26_e32/systems_hybridep_gbs1024_candidate_v1.json \
  configs/stage2/l26_e32/results_otus_h100_20260830_v1.json

git diff -- \
  configs/stage2/l26_e32/optimization_base_v1.json \
  docs/stage2_l26_e32_optimization_handoff.md
```

For a future confirmation, materialize a fresh bounded pipeline profile by
applying `environment` and `bridge_overrides` from the systems candidate to the
existing L26/E32 K200 preflight profile. Do not add an auto-submit helper: the
candidate deliberately contains no holder ID, node names, reservation, output
path, or long-run authorization. It records the measured `2e-4` learning rate
only as short-run context, not as the GBS1024 production LR decision. First run
a three-update fit gate, then the recorded 50/18/32 measurement protocol. Production
materialization remains a separate, explicitly approved change after the
adoption gates pass.
