# Model selection for 100B–1T multilingual tokens

Assessment: 2 October 2026. The user expects 10,000–20,000 GPU-hours;
coverage will be chosen later within 200–500 languages. Calculations below
assume Otus H100 GPU-hours, not interchangeable hours on other accelerators.
The simultaneous GPU allocation and desired completion date remain unspecified.
This is a recommendation and proposed validation sequence, not a launch profile.

## Recommendation

Focus the next optimization effort on **Nemotron Super / LatentMoE**, starting
with the tested **7.69B stored / 1.14B active L35** configuration. Evaluate one
larger variant around **2B active**, provisionally **12–20B stored**, before
freezing the production size. The larger range is a design target, not an
implemented or parameter-count-verified configuration. Preserve the family’s
hybrid and latent-expert mechanisms; determine exact dimensions through a
provider/state ledger and memory preflight.

Use the existing size if the priority is approaching 1T tokens within the
upper budget. Consider the larger size for approximately 300–500B tokens if
it improves multilingual quality at matched allocated cost. Current evidence
does not establish which size wins at those horizons. Do not make a 3B-active
model or a 1T horizon a prerequisite for the project.

The practical efficiency fallback is the tested Qwen3 L33, **8.44B stored /
1.14B active**, not Qwen3.8 Flash Next. Keep its existing results as the
comparison anchor; avoid another broad architecture campaign.

## Evidence supporting the family choice

The canonical [cooled-budget comparison](stage2_compute_budget_benchmarks.md)
contains the completed fourteen-family results at two endpoints:

| Recipe | Near-budget six-task mean | Approximately 69B six-task mean | Final metric leads |
|---|---:|---:|---:|
| Nemotron Super L35 | 40.07% | 41.62% | 12/14 |
| Qwen3 L33 | 40.32% | 41.22% | 2/14 |
| DeepSeek L27 | 40.09% | 41.14% | 0/14 |
| Baseline L26 | 38.03% | 38.38% | 0/14 |

Super also leads both final external text-likelihood measures: FLORES
1.652 versus Qwen’s 1.680 bits/byte; NTREX 0.968 versus 0.976. This supports
Super as the quality-first candidate. Qwen’s stronger budget composite and
lower observed cost support retaining it as the efficiency fallback.

These are single-seed recipe comparisons. Budget endpoints are 460–505
H100-hours, native tokenizers imply different text exposure, and schedules,
precision, context lengths and MTP differ. Metric leads are descriptive;
0.40 percentage points in the final composite does not prove a universal
architecture advantage. SIB200 and Taxi1500 remain below majority-label
baselines, and some scores decline with additional training. Neither endpoint
proves the ranking at 1T tokens or 500 languages.

On this date, the maintained CPU replay verified all eight checksum-bound
summaries and regenerated both endpoint tables and the composite in
`outputs/model_selection_20261002/stage2_replay/`. Command:

```bash
PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m result_analysis.downstream_evaluations.stage2 \
  --profile configs/result_analysis/stage2_endpoint_comparison.json \
  --inputs . --output outputs/model_selection_20261002/stage2_replay
```

Named `conda run -n bridge-train` failed with `NoWritableEnvsDirError`;
the explicit interpreter from that environment succeeded. Existing user
changes and historical training artifacts were left intact.

## What Stage 1 contributes

The current manuscript supports allocating stored expert capacity for broad
multilingual coverage: E1→E32 reduces the matched-exposure K12→K200 penalty
by 83% in the main comparison. It also shows that preserving the mean can
leave individual languages worse off, and that repeated exposure must be
distinguished from unique data at longer horizons.

It does **not** identify the optimal size of Super, Nano or Flash Next. Its
main domain is a Top-1 decoder-only family, E≤32, K≤200 and much shorter
horizons. RN14-stored-reuse predicts loss; the allocation figure uses the
separate M6-ND model. Neither is a calibrated optimizer for Top-22 LatentMoE,
Top-6 Nano, 500 languages or 1T tokens. Do not transfer the fitted expert
coordinate or numerical crossover directly to these families.

The physical-cost appendix is especially relevant: median GPU-hour ratios
versus E1 rise to 1.69 at E32, while mean MFU falls from 35.7% to 22.0%.
Thus, logical-compute benefits need hardware verification.

Before a long run, audit unique data, realized shares, repetition, tokenizer
fertility and held-out loss for each proposed language. At 500 languages,
the existing K200 tokenizer/data/evaluation receipts need extension. A fixed
alpha-0.3 mixture is an experimental starting point, not automatically the
best 1T-token sampling policy. Report macro quality and low-resource/tail
regressions alongside any average. The completed corpus contains FineWeb /
FineWeb2; earlier HQ/STEM curriculum proposals were not implemented.

## Separate status of the two newer branches

**Nano 30B-A3B** differs from the Super L35 quality winner. Its local
AutoModel screens show native-routing EP4 at 82,493–85,469 aggregate tokens/s
on eight H100s, 20.55–21.29% estimated MFU. The allocator-matched EP8 control
was 64,699 tokens/s: a repeated 27.50–32.10% gain. However:

- These are synthetic-data, 12-update screens with eight measured updates.
- The faster configuration uses BF16 Adam moments and lacks the complete
  Bridge balancing contract. Reserved memory reaches about 90.16 GiB/GPU.
- The FP32-master/FP32-moment branch reaches 57,342 tokens/s, 14.29% estimated
  MFU, at a different batch/layout. It is not an isolated precision A/B.
- Native EP8 profiling shows 54.62% exposed communication, dominated by
  combine. The EP4 candidate trace and sustained real-data validation remain
  open. No local multilingual quality result ranks Nano against Super.

Evidence was read directly from the Nano checkout’s
`execution_20260920/ep4_expand_comparison.json` and
`native_fp32adam_gbs128_mbs1_12/metrics.json`. NVIDIA’s current
[performance summary](https://docs.nvidia.com/nemo/automodel/performance/performance-summary)
explicitly enables fake balanced gates in its MoE benchmarks. Its published
throughput is not a native-routing production target with matched semantics.

**Flash Next** has a 23.264B-parameter scaled pilot with 24 layers, GDN,
512 experts, Top-10 routing, GR, Engram, MTP and staged QSA training. Its
real-data diagnostic passed four dense, two indexer and two sparse updates;
it did not complete the 3B-token pilot. Dense updates took 34.90–38.11 seconds
for 262,144 positions, approximately 6.9–7.5k aggregate tokens/s on eight
GPUs. Sparse updates took 121.63–124.13 seconds for the same positions.
These are diagnostic rates, not sustained throughput predictions.

The current specification leaves full released-model parity, lifecycle,
calibration and performance gates open. All checkpoint payloads and released
reference weight shards were subsequently removed at the user’s request;
historical logs and receipts remain. This branch is valuable architecture
research, but presently carries far more implementation risk for the proposed
training budget. Stage 2 Qwen3 quality scores do not validate Flash Next.

## Budget arithmetic

For a recorded endpoint, effective tokens/GPU-hour = native tokens / allocated
training GPU-hours. Linear extensions hold that rate fixed; they do not predict
future quality, scaling, longer context, or changed-size performance.

| Recipe and evidence | 100B GPU-hours | 500B GPU-hours | 1T GPU-hours |
|---|---:|---:|---:|
| Super L35, completed budget endpoint | 1,517 | 7,587 | 15,173 |
| Qwen3 L33, completed budget endpoint | 1,167 | 5,834 | 11,668 |
| DeepSeek L27, completed budget endpoint | 1,253 | 6,267 | 12,533 |
| Nano, BF16-state EP4 repeat, synthetic screen | 2,694 | 13,469 | 26,938 |
| Nano, FP32-state EP8, synthetic screen | 3,875 | 19,377 | 38,754 |

Super’s calculation uses 32,723,959,808 tokens / 496.53 hours; Qwen uses
39,468,400,640 / 460.50; DeepSeek uses 37,434,163,200 / 469.18. These completed
endpoint rates already include their allocated startup/save/shutdown cost.
Nano estimates exclude production overhead and are much weaker evidence.
The rows differ in model size, contexts, hardware layout and recipe.

For planning, reserve 20% of the total allocation for development, calibration,
evaluation and contingency, in addition to the measured production-rate
accounting. At unchanged Super efficiency, the remaining 8,000–16,000 hours
cover approximately **527B–1.055T tokens**. This is why the tested size is a
credible budget anchor. No corresponding measured rate exists for a 2B-active
Super; do not scale it by parameter count and call the result a forecast.

The required effective training rates after that reserve are:

| Total budget | 300B tokens | 500B tokens | 1T tokens |
|---|---:|---:|---:|
| 10,000 GPU-hours | 10,417 tok/s/GPU | 17,361 | 34,722 |
| 20,000 GPU-hours | 5,208 tok/s/GPU | 8,681 | 17,361 |

These are acceptance thresholds, not promised speeds. At 20,000 hours, Nano’s
BF16-state repeat needs about 1.68× its current rate to fit 1T after reserve;
the FP32-state screen needs about 2.42×. Neither improvement is established.

Calendar time for 10,000–20,000 allocated hours is **52–104 days on 8 GPUs**,
**26–52 days on 16**, or **13–26 days on 32**, assuming continuous allocation.
Queueing adds time; fixed-token cost can increase when scaling efficiency falls.

## Stepwise optimization and size decision

1. **Reproduce the tested Super on one four-H100 node.** Audit the actual
   runtime/source bundle, real K200 manifest, optimizer states, routing/MTP,
   checkpoint reload and evaluator. The historical winner uses an isolated
   CUDA 13.2 / TE development / Core override stack, so the checked-in config
   alone is insufficient. Start from the frozen 8K, GBS32, FP32-Adam contract.
   Bind any execution to a verified live holder and produce an explicit
   dry-run envelope before GPU work. A proposed initial cap is 32 allocated
   H100-hours for startup, short profiling and a few single-setting screens;
   stop early on failure. This assessment does not execute that campaign.

2. **Profile early, then improve the measured bottleneck.** The historical
   block-27 trace has 78.16% compute, 9.59% exposed communication and 12.25%
   idle, with many synchronization calls. It predates the exact router-fusion
   winner and requires refresh. Inspect expert GEMM occupancy, recomputation,
   Mamba/MTP cost and launch synchronization. Test justified fusions/graph
   scopes or recomputation changes individually. Keep batch/routing/optimizer
   mathematics fixed. Nano’s inter-node communication diagnosis cannot simply
   be imported. Add DeepEP/overlap only after compatible backend checks and
   profiling justify it. Precision changes such as FP8 require their own
   numerical and learning-curve validation.

3. **Resolve size before exhaustive tuning.** Build one approximately
   2B-active Super candidate with an exact parameter/FLOP/state ledger and
   one-node memory check. Run matched small development pilots against the
   existing size, using common raw held-out text, comparable LR-selection
   effort and quality versus allocated GPU-hours. Include macro bits/byte,
   resource/language regressions and a fixed downstream subset. A 5–10B-token
   pilot per size is a starting envelope, subject to a total selection and
   optimization cap near 5% of the granted budget. Those horizons cannot
   prove the 1T ranking; require a material, repeatable advantage to enlarge.
   Prefer the tested size if evidence remains inconclusive. Recalibrate any
   newly selected training batch; changing GBS or MTP is a recipe experiment.

4. **Confirm the selected shape on one node.** Require two unprofiled
   512-step confirmations within 3%, finite gradients/loss, zero skips/NaNs/
   routed drops, validated balancing and memory headroom, plus a real
   save/restart/evaluation cycle. Promote a systems setting only for a matched
   gain of at least 2%. Record rejected settings. Report useful token
   throughput, architecture-aware model FLOPs and allocated GPU-hour cost.
   Keep recomputation out of useful model FLOPs; count repeated MTP execution
   and hybrid operations explicitly. The old Super 6N MFU and Nano’s hybrid
   FLOP-estimator MFU are not directly comparable. There is no justified
   universal 40–50% MFU requirement for these models.

5. **Scale only after the one-node result is accepted.** Test two nodes with
   EP groups within each four-GPU NVLink domain and DP across nodes as an
   initial candidate. Measure all communication; local expert dispatch does
   not eliminate cross-node parameter/gradient synchronization. Keep the
   global training contract matched. A proposed ≥80% scaling-efficiency gate
   limits cost inflation to ≤25%; require the actual token-budget threshold
   too. Proceed to four/eight nodes only if needed and measured economical.

6. **Choose the production horizon from measured cost.** Freeze the final
   language mixture/tokenizer, LR/batch schedule and evaluation suite before
   admission. Plan explicitly for 100B, 300B, 500B and possibly 1T endpoints,
   preserving a full-state pre-cooldown checkpoint if later extension is
   intended. A completed cooldown is not permission to silently stretch the
   old schedule. Require disjoint evaluation, repetition monitoring and
   language-level quality checks throughout.

The immediate decision is the **Super/LatentMoE family and the existing L35
anchor**. Exact enlarged dimensions, final language coverage, token horizon
and multi-node count remain decisions to earn with the bounded tests above.

## Local sources

- Paper: `external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/`
  (`my_content.tex`, relevant appendix, README and claim/evidence ledger).
- [Stage 2 authority](stage2_status.md), [design](stage2_final_experimental_design.md),
  [benchmarks](stage2_compute_budget_benchmarks.md),
  [corpus contract](multilingual_corpus_strategy.md).
- [Super handoff](stage2_nemotron3_optimization_handoff.md) and
  `configs/stage2/nemotron3_super_l35/{architecture_nemotron3_super_latentmoe_7p69b_a1p14b_v1,runtime_otus_h100_v1}.json`.
- Sibling `nemotron_nano/master-thesis-joel/docs/nemotron3_nano_throughput.md`
  and its linked execution receipts.
- Sibling `qwen_3.8_flash_next/master-thesis-joel/docs/qwen38_flash_next_spec.md`,
  readiness audit and `outputs/qwen38/real_data_diagnostic/summary.json`.

This assessment re-read local evidence and replayed CPU summaries. It did not
run a fresh GPU benchmark, query live scheduler health, change model code,
download weights, or launch training.
