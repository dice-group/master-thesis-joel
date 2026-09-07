# Stage 2: training specification and shape review

Reviewed 2026-09-07 against the Qwen3 and DeepSeek-V3 reports, released base
configurations, local providers, completed Qwen calibration, and the preserved
optimization packages. **Recommendation: keep Qwen L33 and DeepSeek L27.** Both
are defensible scaled family configurations. Their optimality at this scale
has not been established. This document specifies the proposed final runs;
GPU verification, DeepSeek tokenizer training, and final endpoint forecasts
remain unfinished. No training was launched by this review.

## Scientific comparison

Ask **which complete multilingual training recipe produces the best quality
at approximately 500 allocated H100 GPU-hours, and how these recipes compare
at 25/50/75/100% of approximately 69B native token positions**, near 1.14B
active parameters. The author's endpoint update makes 500 hours a comparison
point rather than the total campaign cap. Compare Qwen, Nemotron, and DeepSeek on the retained K200 corpus,
common evaluation documents and benchmark requests. Tokenizers, attention,
expert structure, MTP and precision differ deliberately. These runs can rank
practical recipes; they cannot attribute a difference to one mechanism alone.
Use one training seed per family and report actual costs and realized exposure.

Stage 1 supplies the baseline active-size target, **1,148,878,848**. Its
historical sizing ledger names the M1 all-data Huber fit; it does not establish
an optimum for Qwen or DeepSeek, or automatically become a prediction of a
later fitted law. Keep the Stage 1 out-of-grid prediction test separate.
The original-data baseline is contextual until a baseline on the same retained
Stage 2 data has actually been trained. Historical proposals for a new HQ
curriculum are not evidence of an implemented extra data arm.

## Model shapes and justification

| Setting | Qwen-derived L33 | DeepSeek-V3-derived L27 |
| --- | --- | --- |
| Main layers / hidden width | 33 / 1280 | 27 / 1536 |
| Attention | GQA; 20 query, 4 KV heads; head dimension 128 | MLA; 24 heads; query/KV compression ranks 320/128 |
| MLA head dimensions | — | Non-RoPE query/key 128; RoPE 64; value 128 |
| FFN placement | All 33 layers use experts | First 3 dense, next 24 MoE; one more MoE block in MTP |
| Routed experts / selected per token | 128 / 8 | 256 / 8 |
| Shared experts per MoE layer | None | 1 |
| Expert / dense FFN width | 480 / 3840 (dense FFN unused) | 448 / 3968 |
| Router | Normalized top-8 softmax; auxiliary coefficient 0.001 | Normalized top-8 sigmoid, scale 2.5; 8 groups, select 4 |
| Balancing | Megatron running-prefix global auxiliary loss; see below | Expert-selection bias, update rate 0.001; sequence auxiliary coefficient 0.0001 |
| MTP | None | One prediction module; weight 0.3; shares main embedding/output matrices |
| RoPE for the proposed 4K run | Base 1,000,000; no context-extension scaling | Base 10,000; `rope_type=rope`, scaling factor 1 |
| Normalization | RMSNorm, epsilon 1e-6; QK normalization | RMSNorm, epsilon 1e-6; compressed query/KV normalization |
| Common architectural details | SwiGLU, untied embeddings, no linear bias, no dropout, dropless routing | Same |
| Tokenizer entries / model rows | 151,665 / 151,936 | 128,815 / 129,280 |

Qwen preserves the reference query-projection/hidden ratio of 2 and
expert-width/hidden ratio of 0.375. Eight active experts therefore provide an
aggregate FFN width of 3 times hidden size. Hidden width 1280 is 0.625 times
the 30B reference width. Keeping four KV heads changes the query/KV ratio from
8 to 5: reasonable integer scaling, not an exact isotropic copy. At this
width, depths 32/33/34 give **1.11781/1.14058/1.16336B** active parameters;
33 is closest to the target. Strictly scaling depth by 0.625 would give L30
and 1.07225B active parameters. [Released Qwen configuration][qwen-config]

DeepSeek preserves its expert counts, Top-8 plus shared expert, dense prefix,
head dimensions and one MTP module. Dense/expert FFN widths divided by hidden
width are 2.5833/0.2917, close to the reference 2.5714/0.2857. Query/KV rank
ratios are 0.2083/0.0833 versus 0.2143/0.0714; 24 heads and ranks divisible
by 64 are explicit rounding choices, not proven optima. At the chosen widths,
L26/L27/L28 give **1.12185/1.14859/1.17533B** active parameters including MTP.
Thus L27 is the closest depth under this definition. [Released V3 configuration][ds-config]

| Parameter accounting | Baseline L26 | Qwen L33 | DeepSeek L27 |
| --- | ---: | ---: | ---: |
| Unique active, including training-only MTP | 1,148,878,848 | 1,140,584,448 | 1,148,590,336 |
| Main-model active, excluding MTP | 1,148,878,848 | 1,140,584,448 | 1,117,124,928 |
| Main-model active, excluding embedding/output matrices | 935,886,848 | 751,628,288 | 719,976,768 |
| Unique stored, including MTP | 21,234,450,432 | 8,439,656,448 | 13,947,771,136 |
| Main-model stored, excluding MTP | 21,234,450,432 | 8,439,656,448 | 13,404,338,496 |

**State the matching definition beside this table.** Larger vocabularies
consume part of the active-size allowance: Qwen and DeepSeek have about 20%
and 23% fewer main-model nonembedding active parameters than the baseline.
DeepSeek's MTP contributes 31,465,408 unique active parameters but also reuses
the output head, so counting unique parameters does not measure its FLOPs.
If the question instead requires matching inference-only active size,
DeepSeek L28 would be closer (1.14387B main active). For the current complete
training-recipe comparison, keep L27 and report both conventions.

The counts were independently reconstructed from matrix dimensions on CPU.
Qwen also has an earlier real model-initialization count; DeepSeek still needs
an actual provider/shard count, including MTP and shared-weight deduplication.
Source-backed ledgers live in
`configs/stage2/qwen3_l33/architecture_qwen3_moe_8p44b_a1p14b_v1.json` and
`configs/stage2/architectures/deepseek_v3_mla_moe_13p95b_a1p149b_v1.json`.
Their older scheduling/status fields do not constitute final launch commands.

## Complete proposed training recipe

| Setting | Qwen fresh run | DeepSeek fresh run |
| --- | --- | --- |
| Initialization | Fresh seed 1234; base matrix std 0.02 | Fresh seed 1234; base matrix std 0.006 |
| Residual attention/FFN output projection std | 0.02 / sqrt(66) = 0.00246183 | 0.006 / sqrt(54) = 0.00081650 |
| Context / global batch | 4096 tokens / 64 sequences = 262,144 positions per update | Same |
| Initial topology | 4 H100; TP=PP=CP=ETP=1, EP=4; attention DP=4, expert DP=1 | Same candidate topology |
| Micro batch / accumulation | 2 sequences per rank / 8 microbatches | Same |
| Optimizer | Distributed AdamW; betas (0.9, 0.95), epsilon 1e-8, weight decay 0.1, global clip norm 1.0 | Same |
| Weight-decay mask | Decay matrices, including embeddings/router; exclude one-dimensional normalization parameters and biases | Same; expert selection biases are buffers, not Adam parameters |
| Parameters / computation | BF16; FP32 router probability calculation | Same; no FP8 in the proposed final recipe |
| Master parameters / gradient accumulation and reduction | FP32 / FP32 | FP32 / **explicit FP32 reduction setting**, as in the saved optimized profile |
| Adam first/second moments | FP32 / FP32 | BF16 / BF16, precision-aware optimizer enabled |
| Peak LR | Recalibrate **1.5e-4, 2e-4, 3e-4** on the final one-node runtime; 2e-4 is the historical winner | Calibrate **1.65e-4, 2.2e-4, 3.3e-4** |
| Warmup | Linear from zero over 496 updates (130,023,424 positions) | Same |
| Full-run schedule | Shared WSD prefix; separate final-20% cooldowns for the approximately 500-hour and 69B endpoints | Same study schedule |
| LR at endpoint | 1.125e-6 / 1.5e-6 / 2.25e-6, according to selected peak | 1.2375e-6 / 1.65e-6 / 2.475e-6, according to selected peak |
| Training objective | Causal next-token cross entropy plus router auxiliary loss | Main next-token CE + 0.3 times one-step MTP CE, plus balancing loss |
| End-of-document / packing | Append native EOD; retain packed causal sequences, EOD loss, no attention/position reset at document boundaries | Same policy; MTP shifted targets and terminal masks need verification |
| Auxiliary schedules | Router coefficient remains constant | MTP weight 0.3 and bias update rate 0.001 remain constant in this short study |
| Checkpoints | Immutable 17.25/34.5/51.75/69B milestones, approximately 500-hour endpoint, cooldown parents and rolling recovery saves | Same |
| Duration | Complete the 69B and approximately 500-hour endpoints; report the full campaign cost | Same; tokens at 500 hours and hours at 69B can differ |

For an endpoint of S updates, cooldown begins at 0.8S. With
`r = (step - 0.8S) / (0.2S)`, its LR is
`lr_min + (lr_peak - lr_min) * (1 - sqrt(r))`. Freeze S before full training;
choose S divisible by 20. Apply this rule separately to each endpoint and
resume each cooldown from its own constant-LR parent at 0.8S. Warmup, batch size, cooldown and minimum-LR ratio
are shared study-scale choices, not copied vendor trillion-token schedules.
The published Qwen report does not provide the numeric recipe needed to
derive an optimal LR for our new shape. [Qwen report][qwen-report]

**Initialization is an explicit adaptation.** V3 reports std 0.006, whereas its
released HF configuration contains `initializer_range=0.02`. Prefer the
training report as the base-std authority. The local provider then scales
residual projections by 1/sqrt(2L); this is a Megatron choice, not evidence that
all V3 matrices were initialized that way. CPU provider construction confirmed
the two actual standard deviations above. Keep this existing convention for
the proposed runs and record it; a different initialization would need its own
LR check. Neither std is known to be optimal for these small shapes.
[DeepSeek report, section 4.2][ds-report], [released config][ds-config]

**Precision is explicit in both configuration paths.** The September 8 fix
sets `grad_reduce_in_fp32=true` in both the DeepSeek recipe's mixed-precision
and DDP settings. The prepared optimized preflight also sets both fields,
avoiding dependence on the `bf16_mixed` alias. Archive the resolved
model/optimizer/DDP configuration for each run. BF16 Adam moments remain a
separate choice and still require update/recovery checks. This is not a
reproduction of the vendor's complete FP8 system.

## Tokenizers and data

Train lexical vocabularies on the same **100,000,000 ordered training-only
sentences**; preserve each family's processing graph and reserved-token IDs.
Qwen and Nemotron's definitive artifacts exist; DeepSeek's pilot passed and
its full training is running (see the current status page). Use the pinned published DeepSeek tokenizer only as the processing
and ID specification, never as a fallback pretrained lexical vocabulary.
The BPE training settings are minimum frequency 2, full byte alphabet, no BPE
dropout, fixed corpus order and 64 CPU threads. Native normalization and special
tokens remain family-specific; no chat template or new FIM/data curriculum.
Exact corpus/tokenizer hashes, ID maps and commands are in
[stage2_native_tokenizers.md](stage2_native_tokenizers.md).

Reuse the retained corpus release and physical train/validation splits:
Qwen and Nemotron manifests contain 90,414,024 training and 2,777,301 validation
documents across 200 languages with matching source and sampling-plan identities.
DeepSeek preparation is defined by
`configs/pipeline/profiles/stage2_deepseek_native_tokenizer.json` and
`configs/stage2/tokenization/deepseek_k200_v1.json`; its corpus preparation
correctly refuses to proceed without the locally trained tokenizer manifest.
Validate graph/IDs, normalized round trips and fertility across all 200 languages,
then verify all tokenized train/validation prefixes and document counts.

**Shared corpus does not imply a shared document stream.** The implementation
places each retained language probability into the Megatron blend over
fixed-length tokenized samples. These are sequence/token-budget weights, not
equal raw-document draws. Tokenizer fertility and repeated sampling change
realized document/byte exposure and order. The native K200 manifest records
sampling exponent 0.3 and 200 language weights summing to one. Preserve this
existing vector rather than recomputing it from each tokenizer's corpus size. Record
realized language tokens, bytes and repetition. Exact ordered raw-document
matching would require a different sampler and would change the comparison
with the completed Nemotron run; it is not a current implementation guarantee.

## LR selection and Qwen's topology change

Qwen's existing three 2048-update probes gave macro bits/byte:
**1.5494274 at 1.5e-4, 1.5377369 at 2e-4, 1.5400959 at 3e-4**. This is evidence
for carrying 2e-4 forward. The receipt is
`outputs/pipeline_runs/stage2_qwen3_l33_69b_production_v1/calibration/lr_selection.json`.

However, Megatron's `global_aux_loss` uses the **running prefix of accumulated
microbatches**, resetting it after an optimizer update. The preserved fused
Qwen implementation preserves this calculation on four ranks; it does not
replace it with a full-batch, partition-independent loss. Eight GPUs at MBS2
use GA4; four GPUs at MBS2 use GA8. Their balancing objectives can therefore
differ despite the same 64-sequence batch. A CPU toy calculation with identical
examples confirms partition dependence; it does not estimate its size in training.

For the selected fresh run, freeze **4 GPUs / MBS2 / GA8** and explicitly use
this Megatron balancing variant. Check fused versus unfused loss and gradients
on that same topology. The author now requests Qwen LR recalibration: run
1.5e-4, 2e-4 and 3e-4 on this final runtime, treating the historical 2e-4 result
as prior evidence rather than the new selection. Do not describe the
eight-to-four-GPU transition as automatically semantics-preserving or change
MBS again after calibration.

For each family, use three fresh-init 2048-update probes with the same
within-family sample order, 496-step warmup, no probe cooldown and its final
precision/MTP/initialization settings. DeepSeek's candidates are 1.65e-4,
2.2e-4 and 3.3e-4. Rank healthy candidates by equal-language development
bits per UTF-8 byte. For a relative tie within 0.1%, choose the lower LR.
A proposed ceiling of 48 allocated H100 GPU-hours per new family calibration
includes failures, validation and recovery checks; materialize the actual
requests before scheduling. Qwen's historical 37.2933 hours are additional
research cost, not part of its new selection or a production endpoint.
Report inherited versus new search costs separately. No completed Nemotron
LR-selection receipt has been verified; report its inherited 6e-4 accordingly.

## Systems checks and endpoint

The exact preserved optimization commits are Qwen
`ca0ebc9e7c800ebcdb74e21f2b0f11186f7b4e4a` and DeepSeek
`f8e2b166e96efd616c62edba49f06fbe573e332f`. Their source/sidecar hashes were
checked. Clean snapshots and original timing receipts are linked from
`outputs/stage2_preparation_20260907/preservation_audit.json`.
Qwen measured 97,946 tokens/s over 256 accepted mock updates; DeepSeek measured
87,526 over 46. These are systems measurements, not native-data forecasts.
Use the exact packages as starting points, integrating only necessary runtime,
real-data, checkpoint and evaluation changes; merging both whole branch
histories would overwrite shared runtime code. DeepSeek also uses its pinned
MCore sidecar, not just the superproject's MCore gitlink.

**DeepSeek's saved RoPE optimization is incompatible as packaged.** The V3
report introduces YaRN after 4K base pretraining, supporting plain RoPE for our
run. The saved runtime explicitly requires `rope_type == yarn`; its MLA fused
path obtains cosine/sine caches only on that branch. Changing only the recipe
to plain RoPE will not pass that runtime. Start with **unfused plain RoPE** and
a consistent updated runtime check, or implement and verify a plain-RoPE fusion.
Do not bypass the check while still claiming the old kernel is validated.
Re-measure throughput after this correction. [DeepSeek report, section 4.3][ds-report]

The September 8 preparation implements the unfused option in
`configs/stage2/deepseek_v3_mla_moe/native_preflight_v1.json`. It disables both
the YaRN-only kernel and its kernel-presence requirement, preserves the other
optimized kernels, and selects the locally trained tokenizer. Generate it with:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.experiments.thesis.stage2_deepseek_preflight \
  --config configs/stage2/deepseek_v3_mla_moe/native_preflight_v1.json \
  --output outputs/stage2_preparation_20260907/deepseek_plain_rope_preflight_v1
```

The command uses the clean preserved source snapshot, checks its hashes and
creates a new profile without submitting a job. The original optimization
checkout has additional uncommitted edits and is not the executable source
for this profile. The prepared 142-update mock-data check is only a startup
preflight; it does not replace the native-data gradient, recovery, evaluator
and timing checks or the 2048-update LR probes. Its output includes the exact
replay-script path; run that script's `--check` before any GPU launch.

Qwen keeps the released-base RoPE frequency 1,000,000 from initialization.
The report uses 10,000 before long-context extension; our choice is therefore
a released-config-derived adaptation, supported by the existing calibration,
not an exact reconstruction of early Qwen pretraining. [Qwen report][qwen-report]

Before production, verify actual parameter counts; main/auxiliary/MTP loss and
gradients; no drops/NaNs/skipped updates; and full save/reload including optimizer,
scheduler, RNG, sampler position and DeepSeek expert-bias buffers. Compare fused
CE against its reference with padding and masked targets. Validate the native
main-head scorer separately; config parsing and mock throughput cannot establish
that evaluator correctness. Do not edit the upstream Megatron-LM submodule.

Measure two native-data timing windows and full-state save/restore overhead.
Forecast the approximately 500-hour endpoint with a 5% planning reserve and
an intact cooldown, then freeze its steps/schedule/source/config before full
training. 500 allocated GPU-hours on four H100s corresponds to 125 node-hours.
Count startup, resumes, saves and failures; separately report tokenizer,
calibration and benchmark costs. Report actual costs rather than claiming an
exact 500-hour match. The old Qwen 96,240-step endpoint and 69.18B planning
reference do not define the new run. Preserve its 12.614B-token prefix as a
separate historical run.

## Required checkpoints and the two comparison endpoints

The fresh Qwen and DeepSeek runs use the same 262,144-position update. Round
the 69B target upward to a multiple of 20 updates so quarter milestones and
the 80% cooldown parent occur at complete updates:

| Milestone | Nominal native tokens | Update | Actual token positions |
| --- | ---: | ---: | ---: |
| 25% | 17.25B | 65,805 | 17,250,385,920 |
| 50% | 34.50B | 131,610 | 34,500,771,840 |
| 75% | 51.75B | 197,415 | 51,751,157,760 |
| 69B cooldown parent | 55.20B | 210,576 | 55,201,234,944 |
| 100% | 69.00B | 263,220 | 69,001,543,680 |
| Approximately 500 H100 GPU-hours | Architecture-specific | Forecast after real-data timing | Record actual consumed tokens and allocated hours |

Count main-input token positions, including warmup; do not count auxiliary
MTP targets as additional corpus exposure. These update numbers apply to the
new fixed-batch runs. Historical runs with batch ramps require their recorded
consumed-token counters, not update times the final batch size.

Use a shared constant-LR training prefix after warmup. Save the three quarter
milestones on the 69B path and fork each endpoint's cooldown at 80% of its own
token horizon. The 500-hour fork decays to its endpoint; the 69B path continues
at peak LR until update 210,576 and then decays to update 263,220. Never extend
the 69B path by restarting from the already cooled 500-hour state. The quarter
milestones are ordinary learning-curve snapshots, not separately cooled models.
No extra cooldown branches at 25/50/75% are required.

For each endpoint, count the shared prefix plus that endpoint's branch and
associated overhead. In the total experiment ledger, count the shared training
once and add the actual work of both branches. Thus 500 hours is not a cap on
the complete experiment. The old mock speeds imply roughly 783 Qwen / 876
DeepSeek GPU-hours to process 69B tokens alone, before real-data overhead or
the extra 500-hour cooldown branch; corrected DeepSeek kernels may change this.
These figures are planning estimates, not production promises.

For completed Nemotron and baseline runs, inventory the available milestones,
actual token counts, hours and LR phase. Use the nearest existing checkpoint
selected by token distance and disclose the mismatch; mark missing milestones
as missing. Do not describe their 68.683B/69.071B endpoints as exactly 69.002B.
Compare ordinary snapshots with ordinary snapshots and cooled endpoints with
cooled endpoints, or explicitly identify any unmatched schedule state.
Equal native-token exposure is useful alongside compute comparison, but does
not mean equal raw-document/byte exposure across different tokenizers.

## Execution order

1. Train and audit DeepSeek's tokenizer, then tokenize and audit the retained
   K200 corpus. Qwen can use its existing tokenizer/data concurrently.
2. Resolve DeepSeek's plain-RoPE runtime and explicit precision settings;
   validate Qwen's one-node balancing implementation. Check forward/backward,
   padding/MTP masks, checkpoint recovery and the development evaluator before
   ranking LR probes.
3. Calibrate both families with the three rates above and record the selected
   rate. A family may progress independently once its checks pass.
4. Use real-data timing and save/restore costs to freeze the 500-hour branch
   point, both cooldown schedules, checkpoint retention and exact launch
   profiles. The 69B steps above are already fixed.
5. Start fresh main training with the selected LR and preserve both endpoint
   paths. Evaluate compute-matched and native-token-matched results separately.

No further model-shape search is required. The remaining undefined execution
values are the selected LRs, the measured 500-hour horizon, and the resolved
production profiles; all depend on the bounded preparation above. This update
documents the plan and does not submit calibration or production jobs.

## Evaluation

Use common raw-document byte-normalized loss and the existing zero-shot
Belebele, HellaSwag, XStoryCloze, XCOPA, ARC-Easy and Global-MMLU request sets.
Use each task's declared score, average its language/domain subtasks, then
weight the six tasks equally; report English separately. The current suite
contains 74,000 multilingual and 2,000 English candidate-answer requests per
model, not that many independent questions. `configs/benchmarks/stage2_final_v1.json`
and the `stage2_benchmarks` command prepare the existing checkpoints' scoring
specifications; final Qwen/DeepSeek/baseline checkpoints are added when available.

The current development set contains NFC-normalized documents; compute both
NLL and the UTF-8 byte denominator on that same normalized text for every
family. Label the metric accordingly. The September 8 evaluator fixes retain
all checkpoint parameters while disabling training-only MTP computation for
main-next-token scoring. Training CUDA graphs are disabled for these inference
batches. Optional routing diagnostics are collected only when requested;
otherwise no zero-drop claim is recorded. Requested diagnostics check the
actual main-decoder expert layers, allowing DeepSeek's dense prefix and
Nemotron's hybrid blocks. Small-batch GPU scoring parity is still required.

The main comparison should show **quality versus actual allocated GPU-hours**,
with byte-normalized learning curves, per-task scores and per-language/resource
results. Native-token NLL is a within-family diagnostic. Keep identical raw
evaluation documents, score all valid target tokens, and state any context
truncation differences. Item-level intervals describe evaluation variation,
not training-seed uncertainty. Existing LR-development documents are not an
untouched final test; freeze a disjoint document-ID sample before final scoring
if that claim is desired. Never drop failed task/language cells silently.

## Remaining uncertainties and decisions

| Point | Assessment / recommendation | What resolves it |
| --- | --- | --- |
| Both shapes | Defensible near the declared target; no evidence of a shape error or a globally optimal width/depth/expert combination | Keep both; confirm actual DeepSeek provider counts |
| MTP-inclusive size matching | Suitable for the current training-recipe question; not identical inference capacity | Report both counts. Only reconsider L28 if the research objective changes to inference-only matching |
| Qwen one-node balancing | Known partition dependence; actual impact on convergence is unknown | Same-topology fused/reference comparison and three-rate LR recalibration |
| DeepSeek optimized plain RoPE | Unfused plain-RoPE preflight prepared from the preserved runtime | GPU parity/recovery checks, then native-data timing |
| Initialization and tiny-scale coefficients | Base values have sources; residual scaling, fixed MTP/bias schedules and their small-model optimality are study choices | Keep declared convention; monitor calibration; do not label exact vendor reproduction |
| DeepSeek LR | Published 2.2e-4 is a candidate, not a validated scaled-model LR | Complete the three specified probes |
| Precision | FP32 gradient reduction explicit in recipe and preflight | BF16 moment update/recovery check and archive final resolved profile |
| Exact training duration | New 69B target fixed at 263,220 updates; 500-hour token horizon remains unknown | Real-data timing, branch/overhead forecast and separate endpoint cost ledgers |
| Shared exposure / Nemotron comparison | Same source pool, not identical ordered raw documents or proven equal training costs | Exposure and cost ledgers; locate LR receipt or disclose inherited LR |
| Final evaluator | Routing-layout, optional-diagnostic and main-head setup fixes implemented; GPU scoring still unverified | Main-head, mask/padding, tokenizer and checkpoint-load checks |

The remaining author-level clarification is only needed if the intended claim
is **isolated architecture effects** or **identical inference-only size**. The
current recommendation is the already stated complete-recipe comparison with
both counts disclosed. Missing LR, timing and evaluator evidence should be
resolved by the bounded checks above rather than arbitrary parameter choices.

## Verification and source pointers

This review independently reconstructed parameter counts, checked neighboring
depths, materialized both provider configurations on CPU, inspected residual
initializers and precision overrides, and demonstrated Qwen's prefix dependence
on a synthetic fixed batch. Results are in
`outputs/stage2_preparation_20260907/recipe_shape_and_semantics_audit.json` and
`recipe_provider_config_audit.json` in the same directory. These are analytical/
configuration checks, not a DeepSeek GPU training result. Earlier preparation
passed 18 targeted CPU tests and the tokenizer pipeline dry-run; no new test
suite was added for these documentation changes.

Implementation evidence: `study_recipes/qwen.py`, `study_recipes/deepseek_gemma.py`,
MCore `transformer/moe/router.py` and `distributed/finalize_model_grads.py`,
`transformer/transformer_config.py`, `optimizer/__init__.py`,
`optimizer_param_scheduler.py`, `datasets/blended_dataset.py`, Bridge
`training/mixed_precision.py`, and `stages/tokenization/fineweb_v2_presplit.py`.
The exact optimized Qwen/DeepSeek `runtime_patches.py` files are in the preserved
source snapshots above. Live execution status belongs in
[stage2_status.md](stage2_status.md); tokenizer commands in
[stage2_native_tokenizers.md](stage2_native_tokenizers.md).

[qwen-report]: https://arxiv.org/html/2505.09388v1
[qwen-config]: https://huggingface.co/Qwen/Qwen3-30B-A3B-Base/raw/main/config.json
[ds-report]: https://arxiv.org/html/2412.19437v2
[ds-config]: https://huggingface.co/deepseek-ai/DeepSeek-V3-Base/raw/main/config.json
