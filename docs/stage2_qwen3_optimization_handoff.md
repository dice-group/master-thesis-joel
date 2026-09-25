# Qwen L33 MoE optimization handoff

## 2026-08-16 production update -- supersedes older launch guidance

The historical holder material below remains useful systems evidence, but its
``four-node/69B`` production advice is obsolete.  The runnable authority is
now the **two-node, eight-H100 SXM5** calibration contract
`configs/stage2/qwen3_l33/production_merlin_phase2_2node_69b_v1.json`
(SHA-256 `f11d107abdf7c5fd7af3c3d1f596fab9814e0c1bd8ac55b6f0002794d3670c3f`).
It freezes native Qwen K200 data, sequence length 4096, BF16, MBS2/GBS64,
TP/PP/CP/ETP=1, EP4/DP2, Flex/DeepEP SM20, expert-parallel overlap, Top-8
no-drop routing, and the two Qwen nodes `gpu1001,gpu1202`.  It must never use
the protected active Nemotron nodes `gpu1004,gpu1006`.

Two independent, unprofiled native-data 512-step receipts have now passed the
registered reproducibility gate:

| Receipt | Aggregate tokens/s after warm-up | Median tokens/s | Health |
| --- | ---: | ---: | --- |
| `calibration/throughput512_a/training_health.json` | 125,316.14 | 139,806.41 | zero skips, NaNs, and routed-token drops |
| `calibration/throughput512_b/training_health.json` | 126,076.79 | 140,933.85 | zero skips, NaNs, and routed-token drops |

Their sealed gate is
`outputs/pipeline_runs/stage2_qwen3_l33_69b_production_v1/calibration/throughput_gate.json`:
**125,696.46 aggregate tokens/s** with a 0.607% repeat delta, below the 3%
limit.  This is the current best valid two-node production-candidate
throughput.  It is not a 20% MFU claim and must not be extrapolated to another
topology without a new receipt.

Do not use the Bridge startup line `Total number of parameters in billions:
62.93` as the Qwen parameter ledger.  The Bridge theoretical-memory utility
uses the generic dense `ffn_hidden_size=3840` in that estimate, whereas the
resolved frozen MoE recipe has `moe_ffn_hidden_size=480` for its 128 routed
experts.  The contract's independently derived 1.1406B active / 8.4397B total
ledger is authoritative for logical-FLOP/MFU reporting; the 62.93B line is a
known estimator artifact, not a different executable model.

The old 69.182B-token endpoint would require roughly 1,100--1,280 allocated
H100 GPU-hours at the measured rate, so it is a calibration/reference
quantity, not an equal-budget Stage-2 endpoint.  The scientifically valid
Qwen trajectory is instead an **exact 500 allocated-H100-GPU-hour** run.  Its
final number of steps, WSD cooldown, and 25/50/75/final immutable readouts are
derived only after measured startup/resume/checkpoint overhead is available;
do not guess or reuse the old 69B checkpoint percentages.

Before launch, all of the following must be sealed within the registered 48
H100-GPU-hour calibration cap:

1. The three fresh-init, matched LR probes (1.5e-4, 2.0e-4, 3.0e-4), each with
   the same raw-byte validation set; selection is loss-blind macro BPB, with a
   0.1% tie broken toward the lower LR.
2. A full-state checkpoint-save and same-boundary resume proof (64 -> 80),
   including exact consumed-sample and scheduler-state audits.
3. A final Slurm accounting receipt containing every calibration GPU job,
   including all three byte evaluations, below the 48-hour cap.

The first LR probe, `qwen3-prod-lr150` (Slurm `2444925`), completed its
2,048-step full-state checkpoint and passed the fixed 200-language raw-byte
evaluation (Slurm `2445253`): **1.549427 macro BPB**, 1.549875 pooled BPB,
zero NaN/Inf, skipped updates, and routed-token drops.  Its 2048 checkpoint is
the canonical `iter_0002048` state.  A documented space-padded directory
symlink aliases that exact state solely because the frozen v1 evaluator has a
directory-name formatting defect; hashes of canonical and alias metadata match,
and no checkpoint bytes were copied or changed.  The source lock remains valid.

The second probe, `qwen3-prod-lr200` (Slurm `2445275`), also completed its
2,048-step full-state checkpoint and passed the same fixed raw-byte evaluation
(Slurm `2445389`): **1.537737 macro BPB**, 1.538144 pooled BPB, zero NaN/Inf,
skipped updates, and routed-token drops.  It uses the same documented
compatibility alias and leaves the v1 source lock valid.  The final matched
fresh-init `qwen3-prod-lr300` probe is now active; do not select an LR from
partial training loss.  The completed calibration ledger is **25.9511 / 48.0
allocated H100-GPU-hours**, leaving 22.0489 hours for LR-300 and the recovery
gate.  The calibration source lock must remain unchanged until every v1 gate
finishes.

Once those gates pass, materialize and source-lock the separate v2 contract
with `multilingual_megatron.experiments.thesis.qwen3.budget_production`, then
submit exactly one restart-safe (at most 7,000-step) segment at a time with
`scripts/slurm/submit_qwen3_merlin_phase2_2node_500h.sh next --submit` and
`QWEN_AUTHORIZE_500H_PRODUCTION=1`.  Each segment must produce a training
health receipt, a full-state checkpoint audit, a segment receipt, and a
two-state rolling-retention receipt before the next segment.  Never invoke the
old v1 `segment` action for production.

For scientific reporting, Qwen versus Nemotron is the primary native-data
comparison once both models have scores on the same sealed raw documents using
their respective native tokenizers.  The already-finished baseline is
contextual only where its corpus/sampling differs.  Do not call a quality
comparison complete merely because a Qwen training checkpoint exists.

## 2026-08-17 v2 production receipt -- first segment passed

This section supersedes the unfinished-calibration wording above.  The selected
production LR is **2.0e-4**: the matched macro raw-byte BPBs were 1.5494274121
(1.5e-4), **1.5377369037** (2.0e-4), and 1.5400958976 (3.0e-4).  The complete
calibration ledger charged every attempt, including the failed first resume
attempt: **37.2933333 / 48 allocated H100-GPU-hours**, leaving 10.7066667
hours.  The failure is retained rather than hidden: job `2454652` loaded step
64 but resolved its relative checkpoint-save path from the Bridge working
directory, so its post-run audit saw the stale tracker at 64.  Retrying with
the canonical absolute save path (`2454665`) completed the 64 -> 80 full-state
resume proof.

The runnable authority is now
`configs/stage2/qwen3_l33/production_merlin_phase2_2node_500h_v1.json`
(SHA-256 `9baf64fbf091dafc919c0371c5a29ee546aae82fa3f13f9a93a546321f19fa5c`),
with its separately verified source lock.  It is the exact 500 allocated
H100-GPU-hour trajectory (not the historical 69B-token planning endpoint) and
uses the frozen native-K200, eight-H100 SXM5 recipe described above.

The first restart-safe v2 segment, Slurm `2454715`, ran **0 -> 7,000** on only
`gpu1001,gpu1202`; the protected Nemotron nodes `gpu1004,gpu1006` were not
used.  Its receipt is
`outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/segments/segment_0000000_0007000/segment_receipt.json`:

- 448,000 consumed samples; a valid full state at `iter_0007000` containing
  model, optimizer, RNG, and scheduler state; `latest_checkpointed_iteration`
  is 7,000.
- Zero skipped steps, NaN/Inf events, and routed-token drops across all 7,000
  iterations.  Endpoint loss was 3.230125 and endpoint gradient norm 1.681;
  both are finite.  Isolated timing and gradient outliers recovered on their
  next observed steps and are retained as performance evidence, not silently
  treated as a configuration change.
- Formal all-run mean: **126,046.55 aggregate tokens/s** (2,079.740 ms/step;
  median 122,634.73 tokens/s).  This is a segment receipt, not a replacement
  for the matched 512-step calibration gate.
- The final checkpoint saved successfully in 44.369 s.  Rolling retention is
  applied with step 7,000 retained; no immutable readout is due at this
  boundary.

All four required segment artifacts (`training_health.json`,
`checkpoint_state_audit.json`, `segment_receipt.json`, and
`rolling_retention.json`) are complete and valid.  This gate authorized the
next identical frozen segment, 7,000 -> 14,000, as Slurm `2455373`; every later
promotion remains conditional on the same artifacts, not merely on job exit.

## 2026-08-17 v2 production receipt -- second segment passed

The identical frozen segment `2455373` completed **7,000 -> 14,000** on
`gpu1001,gpu1202`, again without using the protected Nemotron nodes.  Its
authoritative receipt is
`outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/segments/segment_0007000_0014000/segment_receipt.json`:

- The checkpoint pointer and selected full state are both 14,000, with 896,000
  consumed samples and model, optimizer, RNG, and scheduler state present.
- The health receipt records zero skipped updates, NaN/Inf events, and
  routed-token drops for all 7,000 iterations.  Endpoint loss 2.968826 and
  gradient norm 0.231 are finite.
- Formal all-run mean is **126,675.76 aggregate tokens/s** (2,069.4093
  ms/step; median 139,393.81 tokens/s).  This remains a production trajectory
  receipt, not a substitute for the matched calibration comparison.
- Rolling retention is applied with steps 7,000 and 14,000 retained.  The
  source lock was re-verified before promotion.

The registered launcher then submitted only the legal next boundary,
**14,000 -> 21,000** (`2455833`).  Later promotions remain fail-closed on the
same full-state, zero-health-flag, retention, source-lock, reservation, and
node-exclusivity checks.

## 2026-08-17 v2 production receipt -- third segment and launch-retry audit

Slurm `2455833` completed **14,000 -> 21,000** with an independently valid
full state at `iter_0021000` (1,344,000 consumed samples, including model,
optimizer, RNG, and scheduler state).  Its health receipt reports zero skipped
updates, NaN/Inf events, and routed-token drops; endpoint loss was 2.716767 and
gradient norm 0.248.  Its formal all-run mean was **125,648.73 aggregate
tokens/s** (2,086.3244 ms/step).  Rolling retention preserved 14,000 and
21,000 and safely pruned the obsolete rolling 7,000 checkpoint.

The first dependency-launched 21,000 -> 24,060 attempt (`2456315`) is retained
as a **zero-token failed launch**, not hidden or counted as a training receipt.
The CPU-only controller passed its gate but leaked its 4-GB
`SLURM_MEM_PER_NODE` setting into the nested GPU job; although the GPU job
requested full-node memory, its internal training step received only 8 GB
across two nodes and Slurm OOM-killed it before an optimizer iteration.  Its
immutable spec and complete runtime artifacts are archived at
`outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/failed_attempts/attempt_2456315/`.

The controller was corrected to remove controller-only Slurm resource variables
before its nested submission.  The exact same frozen 21,000 checkpoint and
segment were then retried as `2456319`; it launched with the intended 1.46-TB
two-node training-step allocation.  No model, data, LR, tokenizer, routing, or
topology setting changed.  The subsequent CPU-only controller `2456339` is
pre-scheduled with `afterok:2456319` to preserve the next receipt gate without
leaving the Qwen GPUs idle.

Before `2456339` becomes eligible, its runtime controller script was further
hardened against a Slurm `afterok`/`COMPLETING` race: it retries for at most
seven minutes only when the exact predecessor job is the sole remaining target
node occupant.  Any different job on `gpu1001,gpu1202`, any source/receipt
error, or timeout remains fail-closed.  This is controller-only scheduling
logic; it changes neither the frozen source lock nor model/data/training
semantics.  `bash -n` validated the revised script before eligibility.

The immutable two-meter actual-use ledger through the verified 21,000-step
boundary is
`outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/accounting/actual_compute_through_21000_v1.json`.
It records **97.877778 allocated H100 GPU-hours**, **96.996251 log-derived
productive H100 GPU-hours**, and **0.881526 nonproductive allocated H100
GPU-hours**.  The 31-second failed launch `2456315` is explicitly charged only
to allocated time (zero realized tokens); it is not a training receipt.  The
ledger is partial through 21,000 and reports the remaining live/retry work
separately rather than treating it as completed evidence.

## 2026-08-17 v2 production receipt -- 25% checkpoint passed

The corrected retry `2456319` completed **21,000 -> 24,060** with exit
`0:0` and a valid full-state checkpoint at `iter_0024060` (1,539,840 consumed
samples, including model, optimizer, RNG, and scheduler state).  This is the
immutable **25%** readout of the registered 96,240-step 500-H100-hour
trajectory.  Its signed health receipt reports endpoint loss **2.785864** and
gradient norm **0.272**, with zero skipped updates, NaN/Inf events, and routed
token drops.  A single finite intermediate grad-norm excursion to 0.949 at
step 24,002 returned to the normal range before the endpoint; the completed
health receipt remains the gate authority.  Aggregate measured throughput was
**126,255.77 tokens/s** (2,076.2933 ms/step).

The checkpoint/receipt/retention set is complete and valid:
`segment_receipt.json`, `checkpoint_state_audit.json`,
`training_health.json`, and `rolling_retention.json`.  Retention preserves
immutable 24,060 plus rolling 14,000 and 21,000.  The controller `2456339`
then completed in three CPU seconds and successfully submitted `2456706` for
the legal frozen continuation **24,060 -> 28,000**; it is running on
`gpu1001,gpu1202` with the intended 1.46-TB two-node training-step allocation.
Controller `2456714` is pre-scheduled as `afterok:2456706` for the following
legal 28,000 -> 35,000 promotion.  The source lock revalidated after these
controller/accounting-only changes.

The immutable ledger through 24,060 is
`outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/accounting/actual_compute_through_24060_v1.json`:
**112.233333 allocated H100 GPU-hours**, **111.115046 log-derived productive
H100 GPU-hours**, and **1.118288 nonproductive allocated H100 GPU-hours**.
It still charges failed `2456315` to allocated time only and remains partial
until a later verified boundary.

### Automatic 500H continuation controller

Manual per-segment promotion is no longer required for the registered 500H
path.  The CPU-only self-chaining controller
`/tmp/qwen3_500h_autochain_submit.sh` (SHA-256
`8fd39fec4d60c26ba0ab91ae88a0e3c45f8459567dc757591c1063a7157b3e7c`)
performs only this sequence after a successful GPU predecessor: validate the
frozen contract/source lock and previous receipt; create and submit exactly
one legal next GPU segment; parse its Slurm job ID and legal boundary; then
submit its own CPU-only successor with `afterok:<new-gpu-job>`.  It queues no
successor after the final 96,240-step GPU segment.  It never pre-materializes
future specs, and it fails closed on a bad receipt, source drift, non-final
boundary error, or any unexpected target-node occupant.

The script passed `bash -n`, a frozen-contract/source-lock self-test, and a
replay of the real prior handoff output (`2456339` -> GPU `2456706`, endpoint
28,000).  Controller `2456917` is queued as CPU-only
`afterok:2456706`; when the current 24,060 -> 28,000 segment passes, it will
submit 28,000 -> 35,000 and queue the next validated controller.  This is
controller-only scheduling logic, outside the frozen model source lock; it
does not alter model, data, LR, batch, routing, or topology semantics.

#### 2026-08-17 live-handoff correction

`2456706` completed **24,060 -> 28,000** with exit `0:0`; its receipt records
a valid full state at `iter_0028000`, 1,792,000 consumed samples, and zero
skipped updates, NaN/Inf events, and routed-token drops.  The first live
controller (`2456917`) then failed closed with exit `5:0`, before submitting a
GPU child: Slurm clears `Dependency=afterok:...` when a controller begins, so
the original script could no longer identify its predecessor.

The controller was corrected operationally (outside the frozen source lock;
SHA-256 `8f2c80350b63001b04f858b37fe2ea48e2340af0fda026200af2e76409c73420`)
to receive `QWEN_PREDECESSOR_JOB_ID` in every successor submission, verify that
predecessor via `sacct` as `COMPLETED|0:0`, and retain the prior output-path
fallback.  `bash -n` and the frozen-contract/source-lock self-test passed.
The corrective CPU controller `2457176` completed `0:0` in six seconds,
submitted GPU segment `2457177` for the legal **28,000 -> 35,000** continuation
on `gpu1001,gpu1202`, and queued corrected controller `2457178` as
`afterok:2457177`.  `2457177` restored the 28,000 full-state checkpoint and
passed a live 512-step post-resume gate through step 28,512 with zero
skips/NaNs/drops or fatal markers.  This is the live proof of the automatic
chain; no model, data, LR, batch, routing, or topology setting changed.

The immutable actual-use ledger through this verified boundary is
`outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/accounting/actual_compute_through_28000_v1.json`:
**130.555556 allocated H100 GPU-hours**, **129.194467 log-derived productive
H100 GPU-hours**, and **1.361088 nonproductive allocated H100 GPU-hours**.
It includes the 31-second failed GPU allocation `2456315` as allocated-only
time and excludes CPU-only controllers.

## Current decision

This is the Stage 2 Qwen-derived fine-grained MoE: 33 layers, hidden size
1280, 128 routed experts per layer, Top-8, sequence length 4096, and
1,140,584,448 active / 8,439,656,448 total parameters. Keep this geometry,
routing, no-drop policy, tokenizer contract, and optimizer semantics fixed
during systems-only comparisons.

The highest valid one-node mock-data systems measurement is **76,578.64
tokens/s aggregate** and **13.241% logical 6N MFU** on four H100s: BF16, MBS2,
GBS64, EP4, Flex/DeepEP with 24 communication SMs, grouped-GEMM plus
permutation/router/operator/activation fusions, and token-drop telemetry
disabled only after a matched zero-drop reference control. It completed 160/160
updates with no skips/NaNs, 16.352 GiB memory headroom, and a 0.628% late-window
spread. It is a provisional systems result under the local DeepEP compatibility
runtime, not production authorization.

The current eight-GPU holder has cleared its no-model EP4/DP2 gates. The v4
MCore topology receipt exercised local EP4 DeepEP dispatch/permutation/combine
and all four cross-node DP2 groups. The subsequent DP2 receipt correctly ran
the frozen recipe's native 40M-parameter reduce-scatter and parameter
all-gather buckets on all eight ranks: median algorithmic bandwidth was
18.80--20.33 GB/s per rank across BF16 and FP32 variants. This makes EP4/DP2
the prepared two-node candidate, but it is **not model throughput evidence**
and does not authorize a training launch.

An isolated PXB transport comparison was also rejected: its first native
40M-parameter DP2 reduce-scatter failed with `IBV_WC_LOC_PROT_ERR` on
`mlx5_0`/`mlx5_5` and no rank produced a passing record. Keep
`NCCL_NET_GDR_LEVEL=LOC` as the only validated DP2 transport setting on this
holder; do not retry PXB.

The bounded LOC `NCCL_CROSS_NIC=0` comparison also passed all eight ranks, but
is not a performance promotion: versus the default policy it changed BF16
reduce-scatter by +0.91%, BF16 all-gather by -3.67%, FP32 reduce-scatter by
-0.91%, and FP32 all-gather by -1.91%. The subsequent INFO trace showed that
the unset default already selected `crossNic 0`, so this was not a different
chosen topology. It maps DP2 pairs [0,4], [1,5], [2,6], and [3,7] to the four
200-Gb/s IB HCAs `mlx5_0`, `mlx5_3`, `mlx5_4`, and `mlx5_5`; the 25-Gb/s RoCE
`mlx5_1` is enumerated but not used by these channel maps. Leave
`NCCL_CROSS_NIC` and `NCCL_IB_HCA` unset. This remains no-model communication
evidence, not training throughput.

The bounded `NCCL_NET_GDR_LEVEL=PIX` v5 comparison also passed all eight ranks,
but is non-promoted. Its BF16/FP32 reduce-scatter medians changed only
+0.52%/+0.01% versus LOC, while BF16/FP32 all-gather regressed by
2.67%/3.53%. That misses the 2% promotion threshold and is unfavorable for the
frozen overlap path, so keep LOC with `NCCL_CROSS_NIC` unset.

The later final-tuner GBS256 control measured **54,799.85 tokens/s** and
**9.475% logical 6N MFU**, with 16.998 GiB headroom and stable short windows.
It does not supersede the higher GBS64 result. Keep both results separate:
changing GBS changes optimization semantics and requires a matching learning
rate/schedule and quality gate before production. The compact evidence authority
for this distinction is `results_one_node_otus_v1.json` in the config directory.

Before the native-K200 calibration and v2 segment receipts, there was **no
valid eight-GPU Qwen model-throughput receipt**.  The historical eight-GPU
runtime/topology gates below must still not be multiplied, projected, or
relabeled as model throughput; the only measured production-model evidence is
the explicitly cited calibration and segmented-trajectory receipts above.

## Complete receipt ledger

This section is the compact index for a successor. It was reconciled against
every `metrics.json` and `step_receipt.json` in the four campaign roots named
below. A phase with `throughput_evidence=false`, a health-only window, an Nsight
capture, or an invalid receipt is deliberately excluded from the throughput
ranking even when it printed a transient tokens/s value.

### Current-holder one-node model measurements

All rows used four H100s on `gpu1013`, BF16, GBS64, MBS2, EP4, frozen Top-8
no-drop routing, and the local DeepEP compatibility runtime. The clean SM20 and
SM24 rows are the only directly matched communication-SM comparison.

| Receipt phase | Communication SMs / diagnostic change | Aggregate tokens/s | Logical 6N MFU | Decision |
| --- | --- | ---: | ---: | --- |
| `one_node_deepep_control160` | initial control | 75,152.73 | 12.994% | Valid control; superseded by the telemetry-off reference. |
| `one_node_deepep_sm16_measure160_a` | SM16 | 75,189.38 | 13.000% | Valid, lower than the selected SM20/SM24 rows. |
| `one_node_deepep_telemetry_off_measure160_a` | SM20, zero-drop reference retained separately | 76,048.80 | 13.149% | Matched one-node SM20 control. |
| `one_node_deepep_telemetry_off_sm24_measure160_a` | SM24 | **76,578.64** | **13.241%** | Current best valid model measurement; only +0.697% versus SM20 and only one measurement, so candidate only. |
| `one_node_deepep_telemetry_off_sm32_measure160_a` | SM32 | 76,310.02 | 13.194% | Valid, below SM24; do not retry without new profiler evidence. |
| `one_node_deepep_telemetry_off_sm24_cdmconn1_measure160_a` | SM24 with connection-setting diagnostic | 75,993.68 | 13.140% | Valid but lower than clean SM24. |
| `one_node_deepep_telemetry_off_sm24_log8_measure160_a` | SM24 with logging diagnostic | 76,149.31 | 13.166% | Valid but lower than clean SM24. |
| `one_node_deepep_telemetry_off_sm24_ncclwarn_measure160_a` | SM24 with `NCCL_DEBUG=WARN` | 76,024.53 | 13.145% | Valid but lower than clean SM24. |

The matching startup, health, and profiler receipts are retained under
`outputs/pipeline_runs/otus_qwen3_l33_2438755_one_node_deepep_diagnostic_v1/`:
the initial/SM16/SM24/SM32 starts, native-SM24 health check, profile-8 windows,
CDM-connection health checks, and NCCL-WARN health check all passed their
respective health gates where marked valid. They are not steady-state comparison
evidence. In particular, the 77,209 tokens/s NCCL-WARN health sample is not a
16-window throughput result and must not replace the bolded result above.

### Earlier one-node search receipts

These remain relevant because they explain the selected stack and rule out
repeating already-tested changes:

| Campaign / setting | Result | Retained conclusion |
| --- | --- | --- |
| `one_node_ep_compute_opt_v1`, stable all-to-all baseline | 44,797.54 tokens/s, 7.746% MFU | Valid reference (`measure_baseline_a2a_fusedperm_grouped96_retry2`). |
| Same campaign, router/operator/activation fusion | 52,182.50 tokens/s | Faster but plateau-invalid (`measure_fused_compute96`); descriptive only. |
| Same campaign, Flex/DeepEP plus fusions | 74,552.15 tokens/s, 12.890% MFU | Valid; dispatcher replacement was the dominant measured gain (`measure_deepep_fused160_retry1`). |
| `flexible_search_gpu1004_v1`, BF16 GBS256 SM20/SM16/SM24 | 54,799.85 / 54,597.69 / 55,406.04 tokens/s | SM24 was only a +1.11% point estimate; its 64-step confirmation was 53,641.77 tokens/s. No promotion. Different GBS, so not comparable to GBS64 systems rows. |
| Same search, BF16 GBS64 control | 51,391.72 tokens/s | Valid but lower historical control. |
| Same search, FP8 MBS2 GBS64 | 34,706.35 tokens/s, 6.001% MFU | Valid but materially slower; not a BF16 replacement. |
| Same search, BF16 MBS4 and FP8 MBS4/MBS8 variants | OOM or invalid before a complete window | Capacity ceiling is MBS2 for the frozen geometry. |
| Same search, all-gather overlap / all-to-all overlap / ordinary grad overlap | Invalid before a valid measurement | Do not retry ordinary gradient overlap until the `None`-gradient DDP invariant is fixed. |
| Same search, no recomputation and block-scaled FP8 final checks | Incomplete cold step / fail before step 1 | No valid throughput result; block-scaled FP8 needs a genuinely CUDA-12.9-built PyTorch/Transformer Engine stack. |

Nsight phases in both one-node campaigns are diagnostic only. The retained
DeepEP Nsight receipt removes the earlier NCCL SendRecv signature but exposes
combine cost and rank imbalance; it cannot be used as the measured throughput
winner. The remaining `smoke_*`, `*_startup*`, `*_health*`, `*_profile*`,
`nsys_*`, and invalid/retry leaves in these roots are preserved as health or
failure evidence, not unlisted throughput candidates.

### Eight-GPU holder `2438755`: complete systems ledger

| Workstream | What was tried | Result and permanent decision |
| --- | --- | --- |
| EP8/DP1 DeepEP dispatch | Base, `NCCL_CROSS_NIC=0`, LOC, PXB, PIX, IB-only, and exact four-IB-HCA subgroup probes; receipts are the `ep8_nccl_subgroup_probe_*` and `deepep_ep8_qwen_subgroup_preflight_*` roots. | No valid EP8 receipt. The later all-rank LOC/PIX attempts reached dispatch but reported all-zero scale-up counts; EP8/DP1 is blocked on this runtime. Do not consume a new holder repeating transport permutations alone. |
| EP4/DP2 topology revisions | `deepep_ep4_dp2_topology_preflight_gdr_loc_v1` through `v4`, then SM24 `v5`. | v1--v3 are invalid predecessor probes (v2 also lacked `use_transformer_engine_op_fuser`). v4 is the passing SM20 MCore topology receipt; v5 is the passing SM24 MCore topology receipt. Both exercise dispatch, permutation, expert identity, unpermutation, combine, backward, and cross-node DP2 reductions on all eight ranks. |
| Native DP2 collectives at LOC | `dp2_collective_bandwidth_preflight_gdr_loc_v1`. | Passed all eight ranks for 40M-parameter BF16/FP32 reduce-scatter and all-gather buckets. This is the selected two-node transport baseline. |
| Explicit cross-NIC and HCA variants | `...loc_crossnic0_v3`, the INFO trace `...loc_info_v4`, and exact IB-HCA probe variants. | Valid but non-promoted: the default already chose `crossNic 0` and the four 200-Gb/s IB HCAs. Leave `NCCL_CROSS_NIC` and `NCCL_IB_HCA` unset. |
| PXB GDR locality | `dp2_collective_bandwidth_preflight_gdr_pxb_v2`. | Rejected at the first native reduce-scatter with `IBV_WC_LOC_PROT_ERR` (vendor error 81) on `mlx5_0`/`mlx5_5`. Never retry PXB on this allocation. |
| PIX GDR locality | `dp2_collective_bandwidth_preflight_gdr_pix_v5`. | Valid but non-promoted: BF16/FP32 all-gather medians were -2.67%/-3.53% versus LOC. Keep LOC. |
| Full-model chain preparation | `ep4_dp2_startup16`, `ep4_dp2_control512`, `ep4_dp2_sm24_startup16`, and two 512-step SM24 confirmations. | Dry-run passed with `job_count=0`, the exact two-node launch shape, LOC, and inherited cross-NIC/HCA overrides cleared. The full sequence is 29.33 planned GPU-hours and about 3h40 sequentially. It was not launched. |

The ledger above describes the pre-full-model state. It is superseded for the
plain-EP-overlap decision by the measured gate below.

### 2026-08-15: measured eight-GPU EP4/DP2 plain-EP-overlap gate

Gate-0 (`docs/qwen3_moe_gate0_receipt_2026-08-15.md`) identified both holder
nodes as four-GPU H100 SXM5 94-GB NV6 domains. The resulting full-model gate
used all eight GPUs (`gpu1013,gpu1018`), BF16, MBS2/GBS64, sequence 4096,
TP/PP/CP1/ETP1=1, EP4/DP2, Top-8/no-drop routing, DeepEP SM20, LOC DP2, and
direct token-drop telemetry. The only candidate change was
`model.overlap_moe_expert_parallel_comm=false -> true`.

| Matched pair | Control tok/s / MFU / median step | Overlap tok/s / MFU / median step | Paired gain | Decision |
| --- | --- | --- | --- | --- |
| A (`...expert_overlap_gate_v1`) | 124,050.73 / 10.724% / 2,113.2 ms | 137,796.47 / 11.913% / 1,902.4 ms | +11.081% | valid |
| B (`...expert_overlap_repeat_v1`) | 135,349.03 / 11.701% / 1,936.8 ms | 140,688.03 / 12.163% / 1,863.3 ms | +3.945% | valid |

All four receipts completed 160 steps with finite loss/gradients, zero skipped
or NaN iterations, direct zero-drop telemetry (160 records), NCCL 2.30.7 on
all eight ranks, and plateau spread at or below 2.031%. The candidate mean is
139,242.25 tok/s (12.038% mean logical MFU), versus 129,699.88 tok/s for the
matched controls: **+7.357%**. Candidate cross-pair spread is 2.098%; control
throughput itself drifted +9.108% between pairs, which is why only paired
comparisons are promoted.

**Current systems decision:** retain EP4/DP2, SM20, LOC DP2,
`NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=4`, and set
`model.overlap_moe_expert_parallel_comm=true` as the **production-candidate
systems configuration**. It is not yet production-ready: the holder lacked
two sustained 512-step matched confirmations, the native-K200 real-data /
checkpoint-resume confirmation, and explicit production-launch authorization.

## Configuration map

All Qwen authorities are under `configs/stage2/qwen3_l33/`:

- `architecture_qwen3_moe_8p44b_a1p14b_v1.json`: frozen model/data contract.
- `runtime_otus_h100_v1.json`: observed CUDA, PyTorch, DeepEP, NCCL and FP8 status.
- `optimization_base_v1.json`: common bounded campaign and frozen invariants.
- `one_node_ep_compute_opt_v1.json`: historical EP/fusion/dispatcher campaign.
- `flexible_search_gpu1004_v1.json`: last search matrix and production gates.
- `otus_2381739_8gpu_preproduction_v1.json`: fresh two-node, eight-GPU
  preproduction system gate; it is bound only to holder `2381739`.
- `otus_2438755_8gpu_preproduction_v1.json`: current two-node holder receipt
  ledger. EP8/DP1 is blocked; EP4/DP2 has topology and native-DP collective
  receipts but no authorized full-model phase.
- `otus_2438755_8gpu_expert_overlap_gate_v1.json`: completed bounded 8-GPU
  startup/control/candidate gate on holder `2438755`.
- `otus_2438755_8gpu_expert_overlap_repeat_v1.json`: completed fresh matched
  8-GPU repeat that confirmed the plain-EP-overlap winner.
- `production_merlin_phase2_v1.json`: fail-closed four-node handoff.
- `results_one_node_otus_v1.json`: compact measured-result and receipt authority.

Executable recipe: `stage2_qwen3_moe_l33_pretrain_config` in
`src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py`.
Campaign controller: `src/multilingual_megatron/experiments/throughput/otus_stage2_mfu.py`.
Scientific context: `external/research/master_thesis/docs/stage2_experimental_design_decisions.tex`,
especially S2-D10--S2-D13. Treat the JSON architecture as the current executable
authority if the broader thesis working tree is not committed.

## Important negative results

- The matched GBS64 all-to-all control measured 44,797.54 tokens/s. Adding
  router/operator/activation fusion reached 52,182.50 tokens/s (+16.49%), but
  failed the plateau-stability gate and is descriptive rather than promotable.
  Flex/DeepEP reached 74,552.15 tokens/s (+66.42% over the stable control), so
  dispatcher replacement was the dominant measured improvement.
- Matched Nsight diagnostics show that DeepEP removed the NCCL SendRecv
  signature but exposed 18.404 seconds of combine and 5.270 seconds of dispatch.
  Rank 0 had 35.09% idle versus 18.63--19.32% on the other ranks. DeepEP combine
  and rank imbalance are the next profiler-led targets; profile timing is not
  throughput evidence.
- Ordinary gradient-reduce overlap failed before the first update because a
  parameter gradient was `None`. Do not retry it without resolving that DDP
  invariant.
- The two-node EP4/DP2 capacity ladder selected MBS2; MBS4 OOMed during its
  first update at roughly 85--87 GiB in use before another 9.27 GiB request.
  Its MBS2 profiler run completed training, but one Nsight report failed during
  generation, making the overall receipt nonpromotable. The surviving rank
  showed 39.93% exposed communication dominated by NCCL SendRecv.
- The available environment is PyTorch `2.11.0+cu126`. Loading CUDA 12.9 does
  not change the PyTorch build. Transformer Engine block-scaled FP8 therefore
  failed before step 1 because it requires CUDA 12.9 or newer at build/runtime.
- BF16 without recomputation completed only one cold step before the holder
  timed out. It had 33.972 GiB headroom but provides no valid throughput result.
- The previous Nsight run aborted after five steps with a DeepEP NVLink barrier
  timeout. Its partial kernel window is not a valid full-step bottleneck or MFU
  decomposition.
- The last search profile is tied to expired allocation `2414565` on `gpu1004`.
  Copy it to a new profile and change the holder ID, node, ports, campaign root,
  deadline, and allocation end before any new run. Do not overwrite old receipts.

## Longer-term research candidates (not the next live-holder action)

The successor sequence in [Successor-agent handover](#successor-agent-handover)
is authoritative for the next live holder. Do not bypass the EP4/DP2 SM20
control and SM24 confirmation sequence with the broader research ideas below.

1. After a two-node model winner is established, revalidate the Qwen DeepEP
   runtime on the next topology using the exact exports recorded in
   `runtime_otus_h100_v1.json`:

   ```bash
   torchrun --standalone --nproc-per-node=4 \
     scripts/qwen3_deepep_runtime_preflight.py
   ```

2. Re-confirm the GBS64 `measure_deepep_fused160_retry1` setting in two long,
   unprofiled real-data runs before treating it as the systems baseline. Keep
   GBS256 as a separate quality-gated branch; do not combine their throughput
   evidence as if GBS were a systems-only knob.
3. Test block-scaled FP8 only in a separate environment whose PyTorch and
   Transformer Engine are genuinely built against CUDA 12.9 or newer. Start
   with `final_blockwise_fp8_health4`; do not continue after a failed health gate.
4. Profile only the winning healthy candidate. Nsight timing is diagnostic;
   headline throughput must come from matched unprofiled runs.
5. Promote only a candidate with at least 2% median improvement and two long
   unprofiled confirmations within 3% of each other.

Useful controller commands after creating a new holder-bound profile:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.throughput.otus_stage2_mfu \
  inventory --profile <new-profile.json>

PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.throughput.otus_stage2_mfu \
  dry-run --profile <new-profile.json> --phases <phase> [<phase> ...]
```

Inside an existing holder use the controller's adopted `srun --jobid`/extern
path. Never submit a nested Slurm job.

## Production status

The highest one-node result projects to about 306,315 tokens/s at perfect
four-node linear scaling. That corresponds to about 1,016 raw GPU-hours for
70B tokens, or 1,069 GPU-hours with a 5% operational derate, still far below
the 570,000 tokens/s production gate needed for the reservation portfolio. Do
not launch the long run unless a real four-node scale gate clears the configured
threshold.

The 20% logical-MFU target is not itself sufficient for that portfolio: under
the same accounting, 16 H100s at 20% would be 462,687 tokens/s. Clearing the
570k gate requires about **24.64% logical MFU** at 16 GPUs, in addition to
real scale-out efficiency. The two-node `LOC` result is holder-specific; the
four-node launcher clears inherited `NCCL_CROSS_NIC`, `NCCL_NET_GDR_LEVEL`, and
`NCCL_IB_HCA` overrides so a future scale gate cannot accidentally reuse the
non-promoted `CROSS_NIC=0`/PIX or rejected PXB setting.

Still required:

- Separately authorized real-data, checkpoint/resume, and evaluation confirmation
  against the sealed native Qwen K200 Megatron data manifest.
- Promoted learning-rate and schedule receipt.
- Valid winner Nsight analysis.
- Four-node scale-gate receipt.

The tokenizer manifest already exists at
`outputs/pipeline_runs/stage2_native_tokenizers_v1/tokenizers/tokenizer_manifest.json`.

The production launcher is dry-run by default:

```bash
bash scripts/slurm/submit_qwen3_merlin_phase2.sh scale-gate canonical
```

Only after explicit authorization, add `--submit`. Long production additionally
requires `QWEN_LR=<promoted-value>` and all fail-closed receipts checked by the
launcher. It defaults to frozen GBS64/MBS2; GBS256 is an explicit, separately
quality-gated override. Re-query Slurm and the reservation before using any
recorded dates or nodes.

## Prepared 8-GPU preproduction holder

`configs/stage2/qwen3_l33/otus_2438755_8gpu_preproduction_v1.json` records the
current two-node, eight-H100 holder `2438755`. It has a separate campaign root,
a 40 active-GPU-hour controller cap inside the 96 GPU-hour allocation, no nested
submission path, and no authority to start a long production run. The separate
bounded gate and repeat profiles listed above received user-directed authority
for their short full-model measurements only; neither authorizes production.

EP8/DP1 remains blocked: its real DeepEP dispatch failed after the narrow NCCL
probes, with all-zero scale-up counts. Do not retry that path. EP4/DP2 is the
only prepared topology: all expert traffic remains within an NVLink node while
the four DP2 pairs cross nodes. Its two completed gates are:

- `deepep_ep4_dp2_topology_preflight_gdr_loc_v4/metrics.json`
- `dp2_collective_bandwidth_preflight_gdr_loc_v1/metrics.json`

The SM24 version of the same MCore topology path is also valid at
`deepep_ep4_dp2_topology_preflight_gdr_loc_sm24_v5/metrics.json`: all eight
ranks reported the declared 24 DeepEP communication SMs, finite gradients,
correct DP2 reductions, and BF16 forward error no greater than 0.015625. This
is a prerequisite for the SM24 candidate, not model throughput evidence.

The LOC `NCCL_CROSS_NIC=0` comparison is retained at
`dp2_collective_bandwidth_preflight_gdr_loc_crossnic0_v3/metrics.json`; it
did not establish a benefit, so it is non-promoted. The default-policy HCA and
channel-map trace is retained at
`dp2_collective_bandwidth_preflight_gdr_loc_info_v4/metrics.json`: it confirms
that the default already selects `crossNic 0` and routes each DP2 pair over a
distinct 200-Gb/s IB HCA, not the 25-Gb/s RoCE device. No further cross-NIC or
HCA restriction sweep is evidence-supported on this holder. The valid PIX
comparison is retained at `dp2_collective_bandwidth_preflight_gdr_pix_v5/metrics.json`;
it is likewise non-promoted because its BF16/FP32 all-gather medians were
2.67%/3.53% lower than LOC. No additional GDR locality sweep is
evidence-supported on this holder.

The separately retained PXB comparison,
`dp2_collective_bandwidth_preflight_gdr_pxb_v2/step_receipt.json`, is a
negative receipt, not a candidate: it failed the first 40M reduce-scatter with
`IBV_WC_LOC_PROT_ERR` on `mlx5_0`/`mlx5_5`.

They establish runtime/topology viability. The 120k--135k aggregate-token/s
range that follows from the 76,578.64 tok/s one-node receipt was a
pre-measurement planning estimate; the measured eight-GPU plain-EP-overlap
candidate now reaches 137,796.47 and 140,688.03 tok/s in two matched pairs.
The 20% logical-MFU reference is 231,343 tok/s and remains a stretch target,
not a production gate or a claim.

Do not start a new eight-GPU model phase without separate authorization. A
future authorized holder must retain frozen BF16, GBS64, MBS2, Top-8/no-drop,
and optimizer/data semantics, then clear sustained, checkpoint/resume, and
real-data evaluation gates. The completed holder profiles retain the exact
command/environment receipts for the selected EP4/DP2 plain-overlap setting.

The highest one-node SM24 receipt remains a non-promoted topology candidate:
it was only +0.697% versus comparable SM20. The measured two-node winner is
instead the simpler SM20 plain expert-parallel communication-overlap setting.
Do not switch to SM24 without a new matched experiment that beats this
plain-overlap incumbent.

The canonical native-Qwen K200 manifest is now sealed at
`outputs/pipeline_runs/stage2_native_k200_tokenization_v1/tokenized/qwen3_30b_a3b_base_k200_v1/megatron_data_manifest.json`
(SHA-256 `6ac0012e389810ebc01f5e61dd3f7d84c8b582292f7bec13652cad2bb56df1c2`).
It remains a separately authorized real-data and checkpoint/resume confirmation;
mock-data measurements from this holder cannot satisfy that production gate.

### NVIDIA reference boundary

NVIDIA's current NeMo AutoModel table is a single eight-GPU DGX-H100 benchmark:
Qwen3 MoE 30B, BF16, sequence length 4096, GBS512/MBS4/GA16, TP/PP/CP1,
EP8/FSDP8, and TE+DeepEP: 21.773 seconds/global step, 277 model TFLOP/s/GPU,
and 12,040 tokens/s/GPU. Its configuration uses the full
`Qwen/Qwen3-30B-A3B` model, FSDP8, mock data, and a fake balanced gate. The
transferable parts are BF16, sequence length, TE, and DeepEP; we must not copy
its GBS512, FSDP8, idealized routing, or no-gradient-clipping setup into the
scientific Qwen comparison.

The Gate-0 receipt supersedes the older generic-status wording: the local
holder is H100 **SXM5 94 GB**, with a 700-W limit and NV6 connectivity between
every local GPU pair. NVIDIA's table uses a 989-TFLOP/s BF16 denominator;
these receipts retain the existing 989.5 convention (0.05% difference) for
within-study comparability.

With the valid four-GPU result of 76,578.64 aggregate tok/s, perfect
eight-GPU scaling would be 153,157 tok/s. EP8 remains blocked; the selected
EP4/DP2 plain-overlap configuration has measured 137.8k--140.7k aggregate
tok/s in two valid pairs. This remains a systems result, not a scientific
production claim.

## Successor-agent handover

This is the operational handoff, not an authorization to run training. Treat
the current holder campaign as **safety-blocked**, not failed: all
evidence-supported no-model work was exhausted, but the separately authorized
full-model gate was never opened. Preserve every existing receipt and do not
rewrite this holder-bound profile for a later allocation.

### Non-negotiable facts

- Best one-node receipt: **76,578.64 aggregate tok/s, 19,144.66 tok/s/GPU,
  13.241% logical 6N MFU** on four GPUs; it is a one-node systems result only.
- Best valid eight-GPU receipt: **140,688.03 aggregate tok/s, 17,586.00
  tok/s/GPU, 12.163% logical 6N MFU**, from the second plain-EP-overlap
  candidate. Its two matched gains are +11.081% and +3.945%; it is a
  production-candidate systems setting, not production readiness.
- Do not call 20% MFU a production target. Even ideal 16-GPU throughput at 20%
  is 462,687 tokens/s, below the 570k production gate; that gate corresponds to
  about 24.64% logical MFU before scale-out loss.
- EP8/DP1, PXB, explicit cross-NIC/HCA restrictions, and PIX are closed paths
  for this allocation. Do not retest them without new profiler or hardware
  evidence.
- The frozen comparison contract is BF16, GBS64, MBS2, EP4/DP2, 33 layers,
  128 experts, Top-8/no-drop routing, sequence length 4096, the existing
  tokenizer/data contract, and the existing optimizer/schedule semantics.

### Current production-candidate confirmation after a fresh holder

1. Create a new holder-bound profile/root from the completed plain-overlap
   setting; re-run Gate-0 and the short telemetry-on startup on the new nodes.
2. Under explicit bounded full-model authority, run a frozen A/B/A/B sequence:
   `EP4/DP2, SM20, plain-overlap=false` control512-a; the same setting with
   `plain-overlap=true` candidate512-a; then control512-b and candidate512-b.
   Keep the current BF16/GBS64/MBS2/sequence-4096/Top-8/no-drop/LOC contract.
3. Promote only if every receipt is healthy, each paired candidate gain is at
   least 2%, candidate repeat spread is at most 3%, and direct drop telemetry
   remains zero. Do not use the cross-pair absolute control drift as a winner
   criterion; it is why the A/B pairing is required.
4. Separately repeat the promoted configuration with the sealed native-K200
   data, checkpoint/resume, and evaluation gates. Only then seek explicit
   production-launch authority.

### Historical SM24 next-run order (superseded for the current incumbent)

1. Create a **new holder-bound profile and campaign root**. Change only holder
   identity, nodes, ports, allocation end/deadline, and output root; retain the
   frozen model contract and all existing receipts. Never point a new run at
   `otus_2438755_8gpu_preproduction_v1`.
2. Before GPU work, run the controller `inventory`, `gpu-status`, and a full
   dry-run. Confirm the holder is running, has exactly two four-GPU H100 nodes,
   no unexpected active step, and enough remaining wall time. The full
   startup/control/candidate sequence needs at least about four hours including
   margin.
3. Obtain explicit human authorization for the bounded eight-GPU **full-model**
   gate. A holder or no-model systems authorization is insufficient. Do not
   silently edit `full_model_phase_authorization.state`.
4. Run one phase at a time in this immutable order: `ep4_dp2_startup16`;
   `ep4_dp2_control512`; `ep4_dp2_sm24_startup16`;
   `ep4_dp2_sm24_candidate512_a`; then
   `ep4_dp2_sm24_candidate512_b`. Stop immediately for a timeout, nonzero exit,
   OOM, runtime error, non-finite loss/gradient, skipped update, changed routing
   or drop behavior, or missing final iteration.
5. Promote SM24 only if both 512-step records are valid, within 3% of each
   other, and their median throughput is at least 2% above the matched SM20
   control. Otherwise retain SM20 and record the rejection; do not selectively
   quote a startup or profiler value.
6. Only after a two-node winner exists, proceed separately to the four-node
   real-data/checkpoint-resume/evaluation/scale gate. Long production remains
   prohibited until the 570k gate and every configured scientific gate pass.

### Minimal commands for the successor

After creating the new profile, run these non-mutating checks first:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.throughput.otus_stage2_mfu \
  inventory --profile <new-holder-profile.json>

PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.throughput.otus_stage2_mfu \
  dry-run --profile <new-holder-profile.json> --phases \
  ep4_dp2_startup16 ep4_dp2_control512 ep4_dp2_sm24_startup16 \
  ep4_dp2_sm24_candidate512_a ep4_dp2_sm24_candidate512_b
```

Use `run --phase <phase>` only after the documented authorization and only
inside the existing holder. Never submit nested `sbatch` jobs. Record the
command, environment, Slurm inventory, metrics, and explicit promotion decision
for every attempted or rejected phase.

## Preserved evidence

- Highest-throughput campaign root:
  `outputs/pipeline_runs/otus_qwen3_moe_l33_one_node_ep_compute_opt_v1/`.
- Highest-throughput phase: `measure_deepep_fused160_retry1`.
- Final-tuner campaign root:
  `outputs/pipeline_runs/otus_qwen3_moe_l33_gpu1004_flexible_search_v1/`.
- Final-tuner GBS256 control: `bf16_mbs2_gbs256_measure24`.
- Compact matched comparison, profiler attribution, and rejected-setting
  evidence: `configs/stage2/qwen3_l33/results_one_node_otus_v1.json`.
- FP8 failure: `final_blockwise_fp8_health4/step_receipt.json` and its log.
- Partial no-recompute attempt: `final_bf16_no_recompute_measure24/step_receipt.json`.
- The independent final-tuner assessment considered the GBS256 dossier and did
  not evaluate the earlier 74,552.15 tokens/s GBS64 receipt; do not cite its
  54,799.85 "best valid" statement as an exhaustive cross-campaign comparison.
- Bridge commit: `f79fe71e2093e65db3917d9e2ebed66456d4a3f2`.
- Megatron-LM commit: `d0b3b775498a8ae6870075f1a5fc32bc260aa1b3`.

## 2026-08-19 pause status -- 50% checkpoint reached, continuation OOM

This is the authoritative pause point after the `merlin_phase2` reservation
ended.  No Qwen Slurm job is currently running or queued.  The active
production contract remains
`configs/stage2/qwen3_l33/production_merlin_phase2_2node_500h_v1.json`
(contract SHA-256
`9baf64fbf091dafc919c0371c5a29ee546aae82fa3f13f9a93a546321f19fa5c`).

### Verified training progress

- The contiguous verified prefix now ends at **step 48,120**, the immutable
  **50%** readout.  The full-state checkpoint is
  `checkpoints/iter_0048120`; consumed samples are 3,079,680.
- With the frozen GBS64/sequence-4096 geometry, this is
  **12,614,369,280 tokens (12.614B)**.  The completed receipt reports endpoint
  loss 2.564873, gradient norm 0.333, aggregate steady-state throughput
  123,164.85 tokens/s, zero skipped steps, zero NaN/Inf events, and zero routed
  token drops.
- The reservation-free retry `2463471` completed steps 42,000--48,120 on
  `gpu1202` and `gpu1005`; both nodes reported H100 95,830 MiB, 700 W GPUs.
  The earlier reservation-bound attempt `2462945` timed out at step 44,078 and
  produced no checkpoint.
- Raw Slurm accounting for production allocations through this pause is
  **236.0956 allocated H100-GPU-hours**, including failed/timeout allocations
  (jobs `2456315`, `2462945`, and `2465652`); failed allocations contribute no
  productive training tokens.

### Current stopping point

The automatic successor `2465652` attempted steps 48,120--49,000 on
  `gpu1005,gpu1202` and failed after 41 seconds.  Slurm marked the main
  training step `OUT_OF_MEMORY`; the distributed launcher was killed before optimizer
  step 1 (`global_step=0`).  This is a Slurm/cgroup OOM receipt, not a valid
  training segment, and it created no checkpoint or segment receipt.  Its
  successor controller `2465653` was subsequently canceled.  Do not blindly
  rerun this segment before the step-memory/cgroup allocation is audited.

### Remaining horizons

- The active equal-500-H100-GPU-hour contract ends at step **96,240**, or
  **25,228,738,560 tokens (25.229B)**.  From this pause point, that endpoint
  requires **48,120 steps / 12.614B tokens**.  Nine registered segments remain
  after the 48,120 checkpoint: 49,000; 56,000; 63,000; 70,000; 72,180; 77,000;
  84,000; 91,000; and 96,240.
- The separate registered 69B planning contract ends at step 263,910, or
  **69,182,423,040 tokens (69.182B)**.  From step 48,120 that would require
  **215,790 steps / 56.568B tokens**.  It is not part of the current
  scientifically matched 500-H100-hour run and requires a separate budget and
  authorization; the endpoint-reconciliation decision treats it as a
  compute-reference extension, not the equal-budget comparison endpoint.

### Evidence retained for resume

- Valid 50% receipt:
  `outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/segments/segment_0042000_0048120/segment_receipt.json`
- Full-state checkpoint:
  `outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/checkpoints/iter_0048120`
- Successful retry log:
  `outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/segments/segment_0042000_0048120/slurm-2463471.out`
- OOM log:
  `outputs/pipeline_runs/stage2_qwen3_l33_500h_production_v1/segments/segment_0048120_0049000/slurm-2465652.out`

Training is intentionally paused here.  On resume, revalidate the source lock,
checkpoint audit, and the Slurm step-memory allocation before submitting a new
`gpu_h100` segment; preserve the model, data, LR, routing, and parallelism
contract unless a separately authorized decision changes them.
